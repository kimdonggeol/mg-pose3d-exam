"""3D 자세 추론 서버 — POST /infer (JPEG) → 133 관절 2D·3D, GET /health.

구조 (GPU 1장당 프로세스 1개):
  HTTP(aiohttp, 이벤트 루프 1개)
    → CPU 스레드 풀: JPEG 디코딩 + 검출 입력 리사이즈
    → 검출 스레드: 쌓인 요청을 한 번에 묶어 검출 엔진 실행 → 사람 상자 → 자세 입력 잘라내기
    → 자세 스레드: 묶어서 자세 엔진 실행 → 좌표 복원 → 응답
  검출과 자세는 서로 다른 CUDA 스트림에서 겹쳐 돈다.

정밀도: 평소(1·2단계)에는 엄격한 fp32 검출(기준과 거의 같은 결과). 요청이 초당 BUSY_RPS 건 이상 들어오거나
  (3단계 이상) 검출 대기열이 FAST_AT 건 이상 밀리면 검출 백본만 fp16 엔진으로 돌려 검출을 약 1.5배 빠르게 한다
  (연습 사진 정확도 100% → 99.6%).
과부하: 동시 처리 수가 상한을 넘으면 바로 503. 들어오는 속도가 처리 속도의 OVERLOAD_RATIO 배를 넘는
  심한 과부하에서는 상한을 MIN_INFLIGHT 로 줄여 받아 준 요청을 약 0.2초 안에 끝내고,
  처리 한계 근처(가벼운 과부하)에서는 HIGH_INFLIGHT 로 넓혀 순간 몰림을 거절 없이 받는다.
종료(SIGTERM, 인스턴스 강제 종료 포함): /health 만 503 으로 내려 로드밸런서가 빼게 하고,
  그동안 들어오는 요청은 끝까지 처리한다 (DRAIN_MIN_S 이상, 요청이 끊기면 종료, 최대 DRAIN_MAX_S).
한가 표시: 큰 과부하(누적 거절 PEAK_REJECTS 건 이상)를 겪은 뒤 요청이 IDLE_QUIET_S 초 넘게 거의 끊기면
  2초마다 "idle_after_peak" 로그를 남긴다 → 로그 지표 필터 → 경보 → GPU 0대로 축소 (템플릿).

환경 변수
  DET_ENGINE   검출 엔진 (분할이면 "bb.plan,nh.plan")  기본 /app/engines/det_bb.plan,/app/engines/det_nh.plan
  POSE_ENGINE  자세 엔진                               기본 /app/engines/pose.plan
  DET_FAST_ENGINE 과부하용 검출 (없으면 끔)              기본 /app/engines/det_bb_fast.plan,/app/engines/det_nh.plan
  DET_SHAPES   square(기본) | bucket — bucket 이면 사진 비율에 맞춰 640×480 · 480×640 · 640×640 중 가장 작은 검출 입력을 쓴다
               (패딩 계산 절감, 같은 배율이라 상자 동일). 해당 엔진이 없으면 square 로 돌아간다.
  DET_ENGINE_L/DET_ENGINE_P (가로 480×640 · 세로 640×480 검출), DET_FAST_ENGINE_L/_P (과부하용)
  PORT 8080 · DET_BATCH 8 · POSE_BATCH 16 · BUSY_RPS 18 · FAST_AT 6 · MIN_INFLIGHT 5 · HIGH_INFLIGHT 12 · OVERLOAD_RATIO 1.5
  DRAIN_MIN_S 12 · DRAIN_MAX_S 25 · PEAK_REJECTS 2000 · IDLE_QUIET_S 10 · CPU_THREADS 3
  SCALE_OUT_RPS 4 · SCALE_OUT_AFTER_S 300 · SCALE_OUT_RESET_S 20
"""
import asyncio
import json
import logging
import os
import queue
import signal
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepost as pp  # noqa: E402
from cuda_rt import Detector, Pose, Stream, device_name  # noqa: E402

try:
    import orjson

    def dumps(o) -> bytes:
        return orjson.dumps(o, option=orjson.OPT_SERIALIZE_NUMPY)
except ImportError:  # pragma: no cover
    def dumps(o) -> bytes:
        return json.dumps(o, separators=(",", ":")).encode()

ENV = os.environ.get
DET_ENGINE = ENV("DET_ENGINE", "/app/engines/det_bb.plan,/app/engines/det_nh.plan")
POSE_ENGINE = ENV("POSE_ENGINE", "/app/engines/pose.plan")
PORT = int(ENV("PORT", "8080"))
DET_BATCH = int(ENV("DET_BATCH", "8"))
POSE_BATCH = int(ENV("POSE_BATCH", "16"))
DET_FAST_ENGINE = ENV("DET_FAST_ENGINE", "/app/engines/det_bb_fast.plan,/app/engines/det_nh.plan")
DET_SHAPES = ENV("DET_SHAPES", "square")
SHAPE_ENGINES = {   # 입력 (h,w) → (평소 엔진, 과부하용 엔진)
    (480, 640): (ENV("DET_ENGINE_L", "/app/engines/det_bb_480x640.plan,/app/engines/det_nh_480x640.plan"),
                 ENV("DET_FAST_ENGINE_L", "/app/engines/det_bb_fast_480x640.plan,/app/engines/det_nh_480x640.plan")),
    (640, 480): (ENV("DET_ENGINE_P", "/app/engines/det_bb_640x480.plan,/app/engines/det_nh_640x480.plan"),
                 ENV("DET_FAST_ENGINE_P", "/app/engines/det_bb_fast_640x480.plan,/app/engines/det_nh_640x480.plan")),
}
SQ = (640, 640)
FAST_AT = int(ENV("FAST_AT", "6"))
BUSY_RPS = float(ENV("BUSY_RPS", "18"))
MIN_INFLIGHT = int(ENV("MIN_INFLIGHT", "5"))
HIGH_INFLIGHT = int(ENV("HIGH_INFLIGHT", "12"))
OVERLOAD_RATIO = float(ENV("OVERLOAD_RATIO", "1.5"))
DRAIN_MIN_S = float(ENV("DRAIN_MIN_S", "12"))
DRAIN_MAX_S = float(ENV("DRAIN_MAX_S", "25"))
PEAK_REJECTS = int(ENV("PEAK_REJECTS", "2000"))
IDLE_QUIET_S = float(ENV("IDLE_QUIET_S", "10"))
SCALE_OUT_RPS = float(ENV("SCALE_OUT_RPS", "4"))        # 태스크 1대가 이 속도 이상 받는 상태가 이어지면 확장 요청
SCALE_OUT_AFTER_S = float(ENV("SCALE_OUT_AFTER_S", "300"))
SCALE_OUT_RESET_S = float(ENV("SCALE_OUT_RESET_S", "20"))  # 이만큼 속도가 낮으면 지속 시간 초기화
CPU_THREADS = int(ENV("CPU_THREADS", "3"))
MAX_BODY = 20 * 1024 * 1024

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
log = logging.getLogger("pose3d")


def jlog(event: str, **kw):
    log.info(json.dumps({"ts": round(time.time(), 3), "event": event, **kw}, ensure_ascii=False))


class BadImage(Exception):
    pass


class Job:
    __slots__ = ("img", "det_in", "sf", "fut", "loop", "box", "center", "scale", "crop", "shape")

    def __init__(self, img, det_in, sf, fut, loop):
        self.img, self.det_in, self.sf, self.fut, self.loop = img, det_in, sf, fut, loop


def _resolve(job: Job, value=None, exc=None):
    def done():
        if not job.fut.done():
            job.fut.set_exception(exc) if exc else job.fut.set_result(value)
    job.loop.call_soon_threadsafe(done)


def _take(q: queue.Queue, maxn: int) -> list:
    """첫 요청은 기다리고, 나머지는 이미 쌓인 만큼만 (최대 maxn) 가져온다."""
    items = [q.get()]
    while len(items) < maxn:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            break
    return items


class Pipeline:
    avail = {SQ}   # 쓸 수 있는 검출 입력 모양 (__init__ 에서 채움)

    def __init__(self):
        cv2.setNumThreads(1)
        self.det = Detector(DET_ENGINE)
        fast = [x for x in DET_FAST_ENGINE.split(",") if x]
        self.fast = Detector(DET_FAST_ENGINE) if fast and all(Path(x).exists() for x in fast) else None
        # 모양별 검출 (SQ = 위의 640×640). 평소 엔진이 모두 있는 모양만 쓴다.
        self.dets, self.fasts = {SQ: self.det}, {SQ: self.fast}
        if DET_SHAPES == "bucket":
            for shp, (spec, fspec) in SHAPE_ENGINES.items():
                plans = [x for x in spec.split(",") if x]
                if not (plans and all(Path(x).exists() for x in plans)):
                    continue
                fp = [x for x in fspec.split(",") if x]
                self.dets[shp] = Detector(spec)
                self.fasts[shp] = Detector(fspec) if self.fast and fp and all(Path(x).exists() for x in fp) else None
        self.fast_batches = 0  # fp16 검출로 돈 묶음 수 (로그용)
        self.prefer_fast = False  # 심한 과부하 중 (서버 제어 루프가 갱신)
        self.pose = Pose(POSE_ENGINE)
        Pipeline.avail = set(self.dets)
        self.det_bs = min([DET_BATCH] + [d.max_batch for d in self.dets.values()])
        self.pose_bs = min(POSE_BATCH, self.pose.max_batch)
        self.det_stream, self.pose_stream = Stream(), Stream()
        self.det_q, self.pose_q = queue.Queue(), queue.Queue()
        self.cpu = ThreadPoolExecutor(CPU_THREADS, thread_name_prefix="cpu")
        self.done = 0          # 처리 완료 수 (자세 스레드만 증가)
        self.errors = 0

    # ---------------------------------------------------------------- 준비
    def warmup(self) -> float:
        """모든 배치 크기를 한 번씩 돌려 지연 초기화를 끝내고, 초당 처리 장수를 대략 잰다."""
        di = np.full((640, 640, 3), 114, np.uint8)
        pi = np.full((384, 288, 3), 114, np.uint8)
        for shp in self.dets:
            dd = np.full(shp + (3,), 114, np.uint8)
            for b in range(1, self.det_bs + 1):
                self.dets[shp]([dd] * b, self.det_stream)
                if self.fasts[shp]:
                    self.fasts[shp]([dd] * b, self.det_stream)
        for b in range(1, self.pose_bs + 1):
            self.pose([pi] * b, self.pose_stream)
        t0, n = time.perf_counter(), 0
        while time.perf_counter() - t0 < 2.0:
            self.dets.get((480, 640), self.det)([np.full((480, 640, 3) if (480, 640) in self.dets else (640, 640, 3), 114, np.uint8)] * self.det_bs, self.det_stream)
            self.pose([pi] * self.det_bs, self.det_stream)
            n += self.det_bs
        return n / (time.perf_counter() - t0)

    def start(self):
        for fn, name in ((self._det_loop, "det"), (self._pose_loop, "pose")):
            threading.Thread(target=fn, name=name, daemon=True).start()

    # ---------------------------------------------------------------- CPU 단계
    @staticmethod
    def preprocess(body: bytes):
        img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise BadImage("JPEG 디코딩 실패")
        if DET_SHAPES != "bucket":
            det_in, sf = pp.det_resize(img)
            return img, det_in, sf
        det_in, sf = pp.det_resize(img, tight=True)    # 32 의 배수까지만 패딩
        h, w = det_in.shape[:2]
        shp = (480, 640) if (h <= 480 and w <= 640) else (640, 480) if (h <= 640 and w <= 480) else SQ
        if shp not in Pipeline.avail:
            shp = SQ
        if (h, w) != shp:
            canvas = np.full(shp + (3,), 114, np.uint8)
            canvas[:h, :w] = det_in
            det_in = canvas
        return img, det_in, sf

    @staticmethod
    def _crop(job: Job, score: float, box640: np.ndarray):
        job.box = pp.pick_box(score, box640, job.sf, job.img.shape)
        job.crop, job.center, job.scale = pp.pose_crop(job.img, job.box)

    # ---------------------------------------------------------------- GPU 단계
    def _det_loop(self):
        s = self.det_stream
        while True:
            taken = _take(self.det_q, self.det_bs)
            fast_on = self.prefer_fast or len(taken) + self.det_q.qsize() >= FAST_AT
            groups: dict = {}
            for j in taken:                      # 같은 입력 크기끼리 묶는다
                groups.setdefault(j.det_in.shape[:2], []).append(j)
            for shp, jobs in groups.items():
                det = self.dets.get(shp) or self.det
                if fast_on and self.fasts.get(shp):
                    det = self.fasts[shp]
                    self.fast_batches += 1
                try:
                    scores, boxes = det([j.det_in for j in jobs], s)
                    list(self.cpu.map(self._crop, jobs, scores.tolist(), boxes))
                except Exception as e:  # noqa: BLE001
                    self.errors += len(jobs)
                    jlog("det_error", error=repr(e), batch=len(jobs))
                    for j in jobs:
                        _resolve(j, exc=e)
                    continue
                for j in jobs:
                    j.det_in = None
                    self.pose_q.put(j)

    def _pose_loop(self):
        s = self.pose_stream
        while True:
            jobs = _take(self.pose_q, self.pose_bs)
            try:
                locs = self.pose([j.crop for j in jobs], s)
                for j, lc in zip(jobs, locs):
                    k2, k3 = pp.decode(lc, j.center, j.scale, j.img.shape)
                    _resolve(j, (np.round(k2, 3).tolist(), np.round(k3, 6).tolist()))
                self.done += len(jobs)
            except Exception as e:  # noqa: BLE001
                self.errors += len(jobs)
                jlog("pose_error", error=repr(e), batch=len(jobs))
                for j in jobs:
                    _resolve(j, exc=e)


class ScaleSignal:
    """확장 필요 판단 (순수 로직): 대당 도착 속도 a 가 SCALE_OUT_RPS 이상으로 SCALE_OUT_AFTER_S 초 이어지거나
    a >= BUSY_RPS(또는 과부하)이면 즉시 True. 큰 과부하를 겪은 뒤(축소 대상)에는 지속 조건을 끈다."""
    def __init__(self):
        self.high_s = 0.0
        self.low_s = 0.0

    def update(self, a: float, dt: float, overloaded: bool, peaked: bool) -> bool:
        if a >= SCALE_OUT_RPS:
            self.high_s += dt
            self.low_s = 0.0
        else:
            self.low_s += dt
            if self.low_s >= SCALE_OUT_RESET_S:
                self.high_s = 0.0
        if a >= BUSY_RPS or (overloaded and a >= SCALE_OUT_RPS):
            return True
        return (not peaked) and a >= SCALE_OUT_RPS and self.high_s >= SCALE_OUT_AFTER_S


class Server:
    def __init__(self):
        self.pipe: Pipeline | None = None
        self.ready = False
        self.stopping = False
        self.inflight = 0
        self.rate = 0.0            # 최근 초당 처리 수 (지수 평균)
        self.cnt = {"ok": 0, "rejected": 0, "bad_request": 0, "error": 0}
        self.arrivals = 0          # 받은 추론 요청 수 (거절 포함)
        self.last_req = 0.0
        self.overloaded = False    # 심한 과부하 → 상한을 MIN_INFLIGHT 로
        self.idle_after_peak = 0
        self.lat: list[float] = []

    @property
    def limit(self) -> int:
        return MIN_INFLIGHT if self.overloaded else HIGH_INFLIGHT

    async def health(self, _req):
        if self.ready and not self.stopping:
            return web.Response(body=b'{"status":"ok"}', content_type="application/json")
        return web.Response(status=503, body=b'{"status":"starting"}', content_type="application/json")

    async def infer(self, req: web.Request):
        rid = req.headers.get("X-Request-Id") or uuid.uuid4().hex
        hdr = {"X-Request-Id": rid}
        if not self.ready:   # 종료 중(stopping)에도 받는다 — 로드밸런서가 뺄 때까지
            return web.Response(status=503, headers=hdr, text="not ready")
        self.arrivals += 1
        self.last_req = time.time()
        if self.inflight >= self.limit:
            self.cnt["rejected"] += 1
            return web.Response(status=503, headers={**hdr, "Retry-After": "1"}, text="busy")
        self.inflight += 1
        t0 = time.perf_counter()
        try:
            body = await req.read()
            if not body:
                raise BadImage("본문 없음")
            loop = asyncio.get_running_loop()
            img, det_in, sf = await loop.run_in_executor(self.pipe.cpu, Pipeline.preprocess, body)
            job = Job(img, det_in, sf, loop.create_future(), loop)
            self.pipe.det_q.put(job)
            k2, k3 = await job.fut
        except BadImage as e:
            self.cnt["bad_request"] += 1
            return web.Response(status=400, headers=hdr, text=str(e))
        except Exception as e:  # noqa: BLE001
            self.cnt["error"] += 1
            jlog("infer_error", request_id=rid, error=repr(e))
            return web.Response(status=500, headers=hdr, text="inference error")
        finally:
            self.inflight -= 1
        self.cnt["ok"] += 1
        self.lat.append(time.perf_counter() - t0)
        return web.Response(body=dumps({"request_id": rid, "keypoints_2d": k2, "keypoints_3d": k3}),
                            headers=hdr, content_type="application/json")

    async def _load(self, app):
        loop = asyncio.get_running_loop()
        t0 = time.time()

        def init():
            p = Pipeline()
            return p, p.warmup()
        self.pipe, self.rate = await loop.run_in_executor(None, init)
        self.pipe.start()
        self.ready = True
        jlog("ready", seconds=round(time.time() - t0, 1), est_rps=round(self.rate, 1),
             gpu=device_name(), det=DET_ENGINE, pose=POSE_ENGINE,
             det_batch=self.pipe.det_bs, pose_batch=self.pipe.pose_bs)

    async def _control(self, app):
        """2초마다: 들어오는 속도 대 처리 속도로 과부하 정도를 판단하고, 한가 표시를 갱신한다."""
        last_a, last_d, last_t = 0, 0, time.time()
        quiet = 0.0                # 요청이 거의 없던 시간 (초)
        sig = ScaleSignal()
        while True:
            await asyncio.sleep(2)
            if not self.pipe:
                continue
            now = time.time()
            dt = max(1e-3, now - last_t)
            a = (self.arrivals - last_a) / dt
            d = (self.pipe.done - last_d) / dt
            last_a, last_d, last_t = self.arrivals, self.pipe.done, now
            self.overloaded = a > OVERLOAD_RATIO * max(d, self.rate * 0.5, 1.0)
            self.pipe.prefer_fast = self.overloaded or a >= BUSY_RPS
            quiet = quiet + dt if a < 3.0 else 0.0
            self.idle_after_peak = int(self.cnt["rejected"] >= PEAK_REJECTS and quiet >= IDLE_QUIET_S
                                       and not self.stopping)
            if self.idle_after_peak:   # 로그 지표 필터가 이 줄을 세어 GPU 0대 축소 경보를 울린다
                jlog("idle_after_peak", quiet_s=round(quiet), rejected=self.cnt["rejected"])
            elif sig.update(a, dt, self.overloaded, self.cnt["rejected"] >= PEAK_REJECTS) and not self.stopping:
                jlog("scale_out", rate=round(a, 1), high_s=round(sig.high_s))   # 로그 지표 필터 → 확장 경보

    async def _stats(self, app):
        last_done, last_t = 0, time.time()
        while True:
            await asyncio.sleep(10)
            if not self.pipe:
                continue
            now, done = time.time(), self.pipe.done
            r = (done - last_done) / (now - last_t)
            # 일이 밀려 있을 때만 처리량 추정을 갱신 (한가할 때 낮은 값으로 문턱이 줄지 않게)
            if self.inflight > MIN_INFLIGHT // 2:
                self.rate = 0.7 * self.rate + 0.3 * r
            lat, self.lat = sorted(self.lat), []
            pct = (lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))] * 1000, 1)) if lat else (lambda q: None)
            jlog("stats", rps=round(r, 1), inflight=self.inflight, limit=self.limit,
                 fast_batches=self.pipe.fast_batches, idle_after_peak=self.idle_after_peak, est_rps=round(self.rate, 1),
                 det_q=self.pipe.det_q.qsize(), pose_q=self.pipe.pose_q.qsize(),
                 p50_ms=pct(.5), p95_ms=pct(.95), p99_ms=pct(.99), **self.cnt)
            last_done, last_t = done, now

    def app(self) -> web.Application:
        app = web.Application(client_max_size=MAX_BODY)
        app.router.add_get("/health", self.health)
        app.router.add_post("/infer", self.infer)

        async def on_start(a):
            asyncio.create_task(self._load(a))
            a["stats"] = asyncio.create_task(self._stats(a))
            a["control"] = asyncio.create_task(self._control(a))
        app.on_startup.append(on_start)
        return app


def main():
    srv = Server()
    app = srv.app()

    async def run():
        runner = web.AppRunner(app, access_log=None, handle_signals=False)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", PORT, backlog=4096, reuse_address=True)
        await site.start()
        jlog("listening", port=PORT)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        await stop.wait()
        # 종료: 헬스만 내려 로드밸런서가 빼게 하고, 그동안 오는 요청은 계속 처리한다
        srv.stopping = True
        jlog("stopping", inflight=srv.inflight)
        t0 = time.time()
        while time.time() - t0 < DRAIN_MAX_S:
            idle = srv.inflight == 0 and time.time() - srv.last_req > 2
            if time.time() - t0 >= DRAIN_MIN_S and idle:
                break
            await asyncio.sleep(0.2)
        jlog("stopped", seconds=round(time.time() - t0, 1), inflight=srv.inflight)
        await runner.cleanup()

    asyncio.run(run())


if __name__ == "__main__":
    main()

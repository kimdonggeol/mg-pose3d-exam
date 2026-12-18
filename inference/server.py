"""3D 자세 추론 서버 — POST /infer (JPEG) → 133 관절 2D·3D, GET /health.

구조 (GPU 1장당 프로세스 1개):
  HTTP(aiohttp, 이벤트 루프 1개)
    → CPU 스레드 풀: JPEG 디코딩 + 검출 입력 리사이즈
    → 검출 스레드: 쌓인 요청을 한 번에 묶어 검출 엔진 실행 → 사람 상자 → 자세 입력 잘라내기
    → 자세 스레드: 묶어서 자세 엔진 실행 → 좌표 복원 → 응답
  검출과 자세는 서로 다른 CUDA 스트림에서 겹쳐 돈다.

과부하: 처리 대기 중인 요청 수가 '최근 처리량 × MAX_WAIT_S' 를 넘으면 바로 503 을 돌려준다.
대기열을 GPU 한두 번 분량으로만 두어, 받아 준 요청은 과부하 중에도 약 0.3초 안에 끝낸다.
(대기열을 길게 두면 처리량은 몇 % 늘지만 받아 준 요청이 모두 1초 넘게 기다린다)

환경 변수
  DET_ENGINE   검출 엔진 (분할이면 "bb.plan,nh.plan")  기본 /app/engines/det_bb.plan,/app/engines/det_nh.plan
  POSE_ENGINE  자세 엔진                               기본 /app/engines/pose.plan
  PORT 8080 · DET_BATCH 4 · POSE_BATCH 16 · MAX_WAIT_S 0.3 · MIN_INFLIGHT 7 · CPU_THREADS 3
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
DET_BATCH = int(ENV("DET_BATCH", "4"))
POSE_BATCH = int(ENV("POSE_BATCH", "16"))
MAX_WAIT_S = float(ENV("MAX_WAIT_S", "0.3"))
MIN_INFLIGHT = int(ENV("MIN_INFLIGHT", "7"))
CPU_THREADS = int(ENV("CPU_THREADS", "3"))
MAX_BODY = 20 * 1024 * 1024

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
log = logging.getLogger("pose3d")


def jlog(event: str, **kw):
    log.info(json.dumps({"ts": round(time.time(), 3), "event": event, **kw}, ensure_ascii=False))


class BadImage(Exception):
    pass


class Job:
    __slots__ = ("img", "det_in", "sf", "fut", "loop", "box", "center", "scale", "crop")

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
    def __init__(self):
        cv2.setNumThreads(1)
        self.det = Detector(DET_ENGINE)
        self.pose = Pose(POSE_ENGINE)
        self.det_bs = min(DET_BATCH, self.det.max_batch)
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
        for b in range(1, self.det_bs + 1):
            self.det([di] * b, self.det_stream)
        for b in range(1, self.pose_bs + 1):
            self.pose([pi] * b, self.pose_stream)
        t0, n = time.perf_counter(), 0
        while time.perf_counter() - t0 < 2.0:
            self.det([di] * self.det_bs, self.det_stream)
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
        det_in, sf = pp.det_resize(img)
        return img, det_in, sf

    @staticmethod
    def _crop(job: Job, score: float, box640: np.ndarray):
        job.box = pp.pick_box(score, box640, job.sf, job.img.shape)
        job.crop, job.center, job.scale = pp.pose_crop(job.img, job.box)

    # ---------------------------------------------------------------- GPU 단계
    def _det_loop(self):
        s = self.det_stream
        while True:
            jobs = _take(self.det_q, self.det_bs)
            try:
                scores, boxes = self.det([j.det_in for j in jobs], s)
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


class Server:
    def __init__(self):
        self.pipe: Pipeline | None = None
        self.ready = False
        self.stopping = False
        self.inflight = 0
        self.rate = 0.0            # 최근 초당 처리 수 (지수 평균)
        self.cnt = {"ok": 0, "rejected": 0, "bad_request": 0, "error": 0}
        self.lat: list[float] = []

    @property
    def limit(self) -> int:
        return max(MIN_INFLIGHT, int(self.rate * MAX_WAIT_S))

    async def health(self, _req):
        if self.ready and not self.stopping:
            return web.Response(body=b'{"status":"ok"}', content_type="application/json")
        return web.Response(status=503, body=b'{"status":"starting"}', content_type="application/json")

    async def infer(self, req: web.Request):
        rid = req.headers.get("X-Request-Id") or uuid.uuid4().hex
        hdr = {"X-Request-Id": rid}
        if not self.ready or self.stopping:
            return web.Response(status=503, headers=hdr, text="not ready")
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
            jlog("stats", rps=round(r, 1), inflight=self.inflight, limit=self.limit, est_rps=round(self.rate, 1),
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
        # 종료: 헬스를 내려 새 요청을 막고, 처리 중인 요청을 최대 20초 기다린다
        srv.stopping = True
        jlog("stopping", inflight=srv.inflight)
        t0 = time.time()
        while srv.inflight and time.time() - t0 < 20:
            await asyncio.sleep(0.2)
        await runner.cleanup()

    asyncio.run(run())


if __name__ == "__main__":
    main()

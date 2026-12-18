"""N초 동안 0.5초마다 /health 를 불러 응답 시간 분포를 출력"""
import sys, time, urllib.request
url, dur = sys.argv[1], float(sys.argv[2])
lat, fail = [], 0
t0 = time.time()
while time.time() - t0 < dur:
    s = time.perf_counter()
    try:
        urllib.request.urlopen(url + "/health", timeout=5).read(); lat.append((time.perf_counter() - s) * 1000)
    except Exception:
        fail += 1
    time.sleep(0.5)
lat.sort()
q = lambda p: round(lat[min(len(lat) - 1, int(p * len(lat)))], 1)
print(f"헬스 {len(lat)}회 성공 · 실패 {fail} · p50 {q(.5)}ms · p99 {q(.99)}ms · 최대 {round(lat[-1],1)}ms")

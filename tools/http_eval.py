"""사진 폴더의 모든 사진을 서버에 한 번씩 보내 결과를 jsonl 로 저장 (compare.py 로 채점).
  python http_eval.py IMAGES OUT.jsonl [URL] [동시요청=16]
"""
import asyncio, json, sys
from pathlib import Path
import aiohttp

async def main(images, out, url="http://localhost:8080", conc=16):
    files = sorted(p for p in Path(images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    sem, rows, bad = asyncio.Semaphore(int(conc)), {}, 0
    async with aiohttp.ClientSession() as s:
        async def one(p):
            nonlocal bad
            async with sem:
                async with s.post(url + "/infer", data=p.read_bytes(), headers={"X-Request-Id": p.name, "Content-Type": "image/jpeg"}) as r:
                    if r.status != 200:
                        bad += 1; return
                    d = await r.json()
                    assert d["request_id"] == p.name
                    rows[p.name] = {"file": p.name, "keypoints_2d": d["keypoints_2d"], "keypoints_3d": d["keypoints_3d"]}
        await asyncio.gather(*(one(p) for p in files))
    with open(out, "w", encoding="utf-8") as f:
        for k in sorted(rows):
            f.write(json.dumps(rows[k]) + "\n")
    print(f"{len(rows)}장 응답 · 실패 {bad}")

asyncio.run(main(*sys.argv[1:]))

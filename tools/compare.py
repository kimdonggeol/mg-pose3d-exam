"""결과 jsonl 을 연습 정답과 비교한다.

  python compare.py <결과.jsonl> [정답.jsonl]

사진 1장의 오차 = 관절 133개 평균 거리 (2D px, 3D mm). 허용 오차는 정답 파일 첫 줄.
"""
import json
import math
import sys
from pathlib import Path

DEFAULT_ANS = Path(__file__).resolve().parent.parent / "materials/practice_answers_v1/practice_answers_v1.jsonl"


def mean_dist(a, b):
    return sum(math.dist(p, q) for p, q in zip(a, b)) / len(b)


def pct(v, p):
    if not v:
        return 0.0
    v = sorted(v)
    return v[min(len(v) - 1, int(p / 100 * len(v)))]


def main():
    res_path = Path(sys.argv[1])
    ans_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_ANS
    lines = ans_path.read_text(encoding="utf-8").splitlines()
    head = json.loads(lines[0])
    tol = head.get("tolerance") or {"keypoints_2d_px": 3.5, "keypoints_3d_mm": 25.0}
    ans = {a["file"]: a for a in map(json.loads, lines) if "file" in a}
    e2s, e3s, bad = [], [], []
    for line in res_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "file" not in r:
            continue
        a = ans.get(r["file"])
        if a is None:
            continue
        e2 = mean_dist(r["keypoints_2d"], a["keypoints_2d"])
        e3 = mean_dist(r["keypoints_3d"], a["keypoints_3d"]) * 1000
        e2s.append(e2)
        e3s.append(e3)
        if e2 > tol["keypoints_2d_px"] or e3 > tol["keypoints_3d_mm"]:
            bad.append((r["file"], round(e2, 2), round(e3, 1)))
    n = len(e2s)
    print(f"사진 {n}장 · 정답 {n - len(bad)} · 오답 {len(bad)} · 정확도 {(n - len(bad)) / n * 100:.2f}%")
    for name, v, unit in (("2D", e2s, "px"), ("3D", e3s, "mm")):
        print(f"  {name} 평균 {sum(v) / n:.4f}{unit} · p50 {pct(v, 50):.4f} · p99 {pct(v, 99):.4f} · 최대 {max(v):.4f}")
    for b in bad[:20]:
        print("  오답", *b)


if __name__ == "__main__":
    main()

"""COCO val2017 에서 사람이 있는 사진을 무작위로 골라 받는다 (실제 측정과 비슷한 여러 명 사진 검증 세트).

  python make_coco_valset.py --ann instances_val2017.json --out DIR --n 1000 --seed 0
"""
import argparse
import json
import random
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = json.loads(a.ann.read_text(encoding="utf-8"))
    persons = Counter(x["image_id"] for x in d["annotations"] if x["category_id"] == 1 and not x["iscrowd"])
    imgs = {i["id"]: i for i in d["images"]}
    ids = sorted(persons)
    random.Random(a.seed).shuffle(ids)
    pick = ids[:a.n]
    dist = Counter(min(persons[i], 5) for i in pick)
    print(f"사람 있는 사진 {len(ids)}장 중 {len(pick)}장 · 사람 수 분포(5=5명 이상):", dict(sorted(dist.items())))
    out = a.out / "images"
    out.mkdir(parents=True, exist_ok=True)

    def get(i):
        im = imgs[i]
        p = out / im["file_name"]
        if not p.exists():
            urllib.request.urlretrieve(im["coco_url"], p)
        return p.stat().st_size

    with ThreadPoolExecutor(16) as ex:
        sizes = list(ex.map(get, pick))
    (a.out / "list.json").write_text(json.dumps(
        [{"file": imgs[i]["file_name"], "persons": persons[i]} for i in pick]), encoding="utf-8")
    print(f"받음 {len(sizes)}장 · 평균 {sum(sizes) / len(sizes) / 1024:.0f}KB → {out}")


if __name__ == "__main__":
    main()

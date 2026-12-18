"""검출 ONNX 를 앞부분({pre}_bb.onnx)과 뒷부분({pre}_nh.onnx)으로 나눈다 (서로 다른 정밀도로 빌드하려고).

  python split_det.py det.onnx OUTDIR [접두어=det] [자르는 곳=backbone|neck]
  backbone: 백본 | 넥+헤드   ·   neck: 백본+넥 | 헤드
"""
import sys

import onnx
import onnx.utils

src, out = sys.argv[1], sys.argv[2]
pre = sys.argv[3] if len(sys.argv) > 3 else "det"
after = sys.argv[4] if len(sys.argv) > 4 else "backbone"
front = ("/backbone/",) if after == "backbone" else ("/backbone/", "/neck/")

m = onnx.load(src, load_external_data=False)
prod = {o: n.name for n in m.graph.node for o in n.output}
cut = []
for n in m.graph.node:
    if n.name.startswith(front):
        continue
    for i in n.input:
        if prod.get(i, "").startswith(front) and i not in cut:
            cut.append(i)
print("자르는 텐서:", cut)
inp = m.graph.input[0].name
onnx.utils.extract_model(src, f"{out}/{pre}_bb.onnx", [inp], cut)
outs = [o.name for o in m.graph.output]
onnx.utils.extract_model(src, f"{out}/{pre}_nh.onnx", [inp] + cut, outs)  # 꼬리에서 img 의 배치 크기를 씀

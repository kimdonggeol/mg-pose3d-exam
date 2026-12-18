"""ONNX 의 float NCHW 입력 'img' 앞에 uint8 NHWC 입력을 붙인다 (Cast → Transpose).

서버가 사진 바이트(uint8, HWC)를 그대로 GPU 로 보내면 엔진 안에서 float 로 바뀐다 → PyTorch 불필요, 전송량 1/4.
  python u8_input.py in.onnx out.onnx
"""
import sys

import onnx
from onnx import TensorProto, helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
old = next(i for i in g.input if i.name == "img")
dims = [d.dim_param or d.dim_value for d in old.type.tensor_type.shape.dim]   # [n, 3, h, w]
new = helper.make_tensor_value_info("img_u8", TensorProto.UINT8, [dims[0], dims[2], dims[3], 3])
g.input.remove(old)
g.input.insert(0, new)
g.node.insert(0, helper.make_node("Transpose", ["img_f_nhwc"], ["img"], perm=[0, 3, 1, 2], name="/u8/Transpose"))
g.node.insert(0, helper.make_node("Cast", ["img_u8"], ["img_f_nhwc"], to=TensorProto.FLOAT, name="/u8/Cast"))
onnx.save(m, dst, save_as_external_data=False)
print(dst, "입력:", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.input])

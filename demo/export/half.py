from pathlib import Path
BUILD = Path(__file__).resolve().parent / 'build'
import onnx, numpy as np
from onnx import numpy_helper, helper, TensorProto
m=onnx.load(BUILD / 'cm32.onnx'); g=m.graph
new_init=[]; casts=[]; n=0
for t in list(g.initializer):
    a=numpy_helper.to_array(t)
    if a.dtype==np.float32 and a.size>=4096:
        h=numpy_helper.from_array(a.astype(np.float16),t.name+'_h'); new_init.append(h)
        casts.append(helper.make_node('Cast',[t.name+'_h'],[t.name],to=TensorProto.FLOAT)); n+=1
    else: new_init.append(t)
del g.initializer[:]; g.initializer.extend(new_init)
nodes=list(g.node); del g.node[:]; g.node.extend(casts+nodes)
onnx.checker.check_model(m); onnx.save(m,BUILD / 'cm16.onnx'); print(n,'casted')

import sys, json, torch, numpy as np
from pathlib import Path
CODE = Path(__file__).resolve().parents[2] / "code"
BUILD = Path(__file__).resolve().parent / "build"
BUILD.mkdir(exist_ok=True)
sys.path.insert(0,str(CODE))
from model import Encoder, Head, CLASSES
from scene_model import SceneEnsemble, visual_descriptors, MODEL_NAME
torch.set_grad_enabled(False)
b=torch.load(CODE / 'results/Emotion6.pt',map_location='cpu',weights_only=True)
enc=Encoder()
heads={}
for n in ['ANFIS','ResNet18','Hybrid']:
    h=Head(n); h.load_state_dict(b['states'][n][0]); heads[n]=h.eval()
scene=SceneEnsemble(b)
class All(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.enc=enc; s.a=heads['ANFIS']; s.r=heads['ResNet18']; s.h=heads['Hybrid']
        s.sh=torch.nn.ModuleList(scene.heads)
        s.register_buffer('mean',b['mean']); s.register_buffer('scale',b['scale'])
        s.register_buffer('center',b['center']); s.register_buffer('spread',b['spread'])
    def forward(s,color,crop,whole):
        e=(s.enc(crop)-s.mean)/s.scale
        pa=s.a(color,e).softmax(1); pr=s.r(color,e).softmax(1); ph=s.h(color,e).softmax(1)
        views=torch.cat([whole,whole.flip(3)])
        st=visual_descriptors(s.enc,views,color.repeat(2,1))
        x=(st-s.center)/s.spread
        pe=torch.stack([hd(x).softmax(1) for hd in s.sh]).mean(0).mean(0,keepdim=True)
        _,w=s.a.fuzzy(color)
        return torch.cat([pa,pr,ph,pe],0), w
m=All().eval()
c=torch.rand(1,16)*.5; x=torch.randn(1,3,224,224); y=torch.randn(1,3,224,224)
torch.onnx.export(m,(c,x,y),BUILD / 'cm32.onnx',input_names=['color','crop','whole'],output_names=['probs','strength'],opset_version=17,dynamo=False)
# ANFIS params for JS
f=heads['ANFIS'].fuzzy
json.dump(dict(shift=f.shift.tolist(),width=f.width.tolist(),grid=f.grid.tolist(),local=f.local.tolist(),classes=CLASSES),open(BUILD / 'anfis.json','w'))
ref=m(c,x,y); np.save(BUILD / 'ref.npy',ref[0].numpy()); torch.save((c,x,y),BUILD / 'inp.pt')
print('ok')

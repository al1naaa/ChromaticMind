"""ChromaticMind. Shared training and inference implementation, AI-assisted (see README)."""
from pathlib import Path
import itertools
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

ASSETS = Path(__file__).resolve().parent / "assets"
CLASSES = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]
BILINEAR = Image.Resampling.BILINEAR

def conv(inp, out, stride=1):
    return nn.Conv2d(inp, out, 3, stride, padding=1, bias=False)

class Block(nn.Module):
    def __init__(self, inp, out, stride):
        super().__init__()
        self.conv1, self.bn1 = conv(inp, out, stride), nn.BatchNorm2d(out)
        self.conv2, self.bn2 = conv(out, out), nn.BatchNorm2d(out)
        self.downsample = nn.Sequential(nn.Conv2d(inp,out,1,stride,bias=False),nn.BatchNorm2d(out)) if stride != 1 else nn.Identity()

    def forward(self, x):
        residual = self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x)))))
        return torch.relu(residual + self.downsample(x))

class Encoder(nn.Module):
    """ResNet-18 residual feature extractor compatible with official torchvision parameters."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,64,7,2,3,bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(3,2,1)
        inp = 64
        for i,out in enumerate([64,128,256,512],1):
            setattr(self,f"layer{i}",nn.Sequential(Block(inp,out,1 if i==1 else 2),Block(out,out,1)))
            inp = out
        weights = torch.load(ASSETS/"resnet18-f37072fd.pth", weights_only=True, map_location="cpu")
        del weights["fc.weight"], weights["fc.bias"]
        self.load_state_dict(weights)
        self.requires_grad_(False)
        self.eval()

    def forward(self,x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x)))).mean((2,3))

def features(image):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    small = rgb.copy()
    small.thumbnail((240,240),BILINEAR)
    hue,sat,value = np.moveaxis(np.asarray(small.convert("HSV"),dtype=np.float32)/255,2,0)
    # CIE L* from linear sRGB luminance, range 0..1.
    pixels = np.asarray(small,dtype=np.float32)/255
    linear = np.where(pixels<=.04045,pixels/12.92,((pixels+.055)/1.055)**2.4)
    lum = linear @ np.array([.2126,.7152,.0722],np.float32)
    light = (116*np.where(lum>(6/29)**3,np.cbrt(lum),lum/(3*(6/29)**2)+4/29)-16)/100
    warm = (sat*((hue<=1/6)|(hue>=11/12))).mean()
    hist = [np.mean(sat*np.maximum(0,1-12*np.abs((hue-k/12+.5)%1-.5))) for k in range(12)]
    color = np.array([light.mean(),sat.mean(),warm,light.std(),*hist],np.float32)
    w,h = rgb.size
    resized = rgb.resize((round(w*256/min(w,h)),round(h*256/min(w,h))),BILINEAR)
    x,y = (resized.width-224)//2,(resized.height-224)//2
    crop = np.asarray(resized.crop((x,y,x+224,y+224)),dtype=np.float32)/255
    crop = (crop-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    return torch.from_numpy(color), torch.from_numpy(crop.transpose(2,0,1).copy())

class Fuzzy(nn.Module):
    """First-order Sugeno rules with trainable memberships and consequents."""
    def __init__(self, classes=7):
        super().__init__()
        self.shift = nn.Parameter(torch.zeros(3,3))
        self.width = nn.Parameter(torch.zeros(3,3))
        self.register_buffer("grid",torch.tensor(list(itertools.product(range(3),repeat=3))))
        self.local = nn.Parameter(torch.zeros(27,4,classes))

    def forward(self,c):
        centers = c.new_tensor([.15,.5,.85])+.14*self.shift.tanh()
        sigma = .08+.35*self.width.sigmoid()
        log_mu = -.5*((c[:,:3,None]-centers)/sigma)**2
        strength = sum(log_mu[:,d,self.grid[:,d]] for d in range(3)).softmax(1)
        inputs = torch.cat([c[:,:3],torch.ones_like(c[:,:1])],1)
        logits = torch.einsum("br,bk,rke->be",strength,inputs,self.local)
        return logits,strength

class Head(nn.Module):
    def __init__(self,kind,classes=7):
        super().__init__()
        self.kind = kind
        if kind in ("ANFIS","Hybrid"):
            self.fuzzy = Fuzzy(classes)
        if kind in ("ResNet18","Hybrid"):
            self.visual = nn.Sequential(nn.Dropout(.25),nn.Linear(512,classes))

    def forward(self,c,v):
        if self.kind == "ANFIS":
            return self.fuzzy(c)[0]
        output = self.visual(v)
        return output+self.fuzzy(c)[0] if self.kind=="Hybrid" else output

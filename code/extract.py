"""Rebuild the frozen feature cache from the original archives. No labels enter the encoder."""
from pathlib import Path
import io, csv, zipfile, sys
from PIL import Image
import numpy as np
import torch
from model import Encoder, features, CLASSES
from scene_model import visual_descriptors, full_view

DATA = Path(__file__).parent / "data"
ART = ["amusement", "anger", "awe", "contentment", "disgust", "excitement", "fear", "sadness"]

def records(archive, name):
    if name == "Emotion6":
        lines = archive.read("Emotion6/ground_truth.txt").decode().splitlines()
        for row in list(csv.reader(lines, delimiter="\t"))[1:]:
            yield "Emotion6/images/"+row[0], list(map(float,row[3:10]))
    else:
        for path in sorted(archive.namelist()):
            f = Path(path).name.lower()
            if f.endswith(".jpg") and not f.startswith("."):
                label = next(k for k in ART if f.startswith("sad_" if k == "sadness" else k+"_"))
                yield path, [float(k == label) for k in ART]

@torch.inference_mode()
def extract(path, name):
    torch.set_num_threads(4)
    encoder = Encoder()
    names, targets, hashes, colors, crops, scenes = [], [], [], [], [], []
    with zipfile.ZipFile(path) as z:
        rows = list(records(z, name))
        for start in range(0, len(rows), 24):
            c, v, w = [], [], []
            for file, y in rows[start:start+24]:
                with Image.open(io.BytesIO(z.read(file))) as im:
                    color, crop = features(im)
                    c.append(color)
                    v.append(crop)
                    w.append(full_view(im))
                    gray = np.asarray(im.convert("L").resize((9,8),Image.Resampling.LANCZOS))
                    hashes.append(int.from_bytes(np.packbits(gray[:,1:]>gray[:,:-1]).tobytes(),"big"))
                names.append(file.removeprefix("Emotion6/images/"))
                targets.append(y)
            C, V, W = map(torch.stack,(c,v,w))
            colors.append(C)
            crops.append(encoder(V))
            scenes.append(torch.stack([visual_descriptors(encoder,x,C) for x in (W,W.flip(3))],1))
            if start % 240 == 0: print(name, start, len(rows),flush=True)
    y = np.array(targets, np.float32)
    assert (y>=0).all() and np.allclose(y.sum(1),1,atol=.002)
    np.savez_compressed(DATA/(name+".npz"), names=names, hashes=np.array(hashes,np.uint64),
        classes=CLASSES if name=="Emotion6" else ART, y=y/y.sum(1,keepdims=True),
        color=torch.cat(colors).numpy(), crop=torch.cat(crops).numpy(), whole=torch.cat(scenes).numpy())
    print(name, len(names), "complete")

if __name__ == "__main__":
    for path in sys.argv[1:]:
        extract(path, "Emotion6" if "emotion6" in Path(path).name.lower() else "ArtPhoto")

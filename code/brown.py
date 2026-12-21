"""Controlled ANFIS experiment. Pixel measurements are independent of the labels."""
from pathlib import Path
import io
import zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from train import DATASETS, OUT, ROOT, fit, js_rows, predict, prepare

SEEDS_BROWN = (2026, 21, 57, 103, 311)
CONDITIONS = ("Original", "Brown downweighted", "Uniform reduction")


def brown_mask(image):
    """A soft proxy for dark orange. Breakpoints are our operational definition."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    rgb.thumbnail((240,240),Image.Resampling.BILINEAR)
    h,s,v = np.moveaxis(np.asarray(rgb.convert("HSV"),np.float32)/255,2,0)
    def ramp(x,a,b):
        return np.clip((x-a)/(b-a),0,1)
    hue = ramp(360*h,10,20)*(1-ramp(360*h,40,50))
    value = ramp(v,.10,.20)*(1-ramp(v,.60,.75))
    mu = hue*ramp(s,.20,.40)*value
    return rgb,mu,s


def extract_brown(path,name):
    with np.load(ROOT/"data"/(name+".npz")) as source:
        names = source["names"]
    result = []
    with zipfile.ZipFile(path) as z:
        for file in names:
            key = ("Emotion6/images/" if name=="Emotion6" else "") + file
            with Image.open(io.BytesIO(z.read(key))) as im:
                _,mu,s = brown_mask(im)
                result.append((file,mu.mean(),(mu*s).mean()))
    pd.DataFrame(result,columns=["image","coverage","warm_brown"]).to_csv(
        ROOT/"data"/(name+"_brown.csv"),index=False)


def variants(d):
    features=pd.read_csv(ROOT/"data"/(d["name"]+"_brown.csv"))
    assert np.array_equal(features.image,d["names"])
    warm = d["color"][:,2]
    brown = torch.tensor(features.warm_brown.to_numpy(),dtype=warm.dtype)
    assert (brown>=0).all() and (brown<=warm+1e-6).all()
    # Every pixel in the proxy's support already belongs to our warm hue range.
    train = d["tr"]
    ratio = .5*brown[train].sum()/warm[train].sum()
    levels = [warm, warm-.5*brown, warm*(1-ratio)]
    assert torch.allclose(levels[1][train].mean(),levels[2][train].mean(),atol=1e-6)
    return features,dict(zip(CONDITIONS,levels)),float(ratio)


def experiment(d,fit_fn=fit):
    features,levels,ratio=variants(d)
    test=d["te"]
    y=d["y"][test]
    results=[]
    rows=[]
    for cond,values in levels.items():
        changed=d.copy()
        changed["color"]=d["color"].clone()
        changed["color"][:,2]=values
        for seed in SEEDS_BROWN:
            net,curve=fit_fn(changed,"ANFIS",seed)
            q=predict(net,changed,test)
            correct=(q.argmax(1)==y.argmax(1)).float()
            loss=(js_rows(y,q) if d["name"]=="Emotion6" else
                  -(y*q.clamp_min(1e-10).log()).sum(1))
            results.append(dict(dataset=d["name"],condition=cond,seed=seed,
                    epoch=int(np.argmin(curve))+1,validation=min(curve),
                    accuracy=float(correct.mean()),loss=float(loss.mean())))
            rows.append(pd.DataFrame(dict(dataset=d["name"],condition=cond,seed=seed,
                image=d["names"][test.numpy()],group=d["groups"][test.numpy()],
                coverage=features.coverage.to_numpy()[test.numpy()],
                correct=correct.numpy(),loss=loss.numpy())))
    return pd.DataFrame(results),pd.concat(rows,ignore_index=True),ratio


def intervals(rows):
    # Average paired losses over seeds, then bootstrap groups instead of seed runs.
    per_image=rows.pivot_table(index=["group","image"],columns="condition",values="loss")
    scores=[]
    for reference in ("Original","Uniform reduction"):
        diff=per_image["Brown downweighted"]-per_image[reference]
        grouped=diff.groupby(level=0).agg(["sum","size"]).values
        rng=np.random.default_rng(2026)
        ids=rng.integers(len(grouped),size=(5000,len(grouped)))
        sums=grouped[ids].sum(1)
        lo,hi=np.percentile(sums[:,0]/sums[:,1],[2.5,97.5])
        scores.append(dict(dataset=rows.dataset.iloc[0],reference=reference,
                           difference=diff.mean(),low=lo,high=hi))
    return pd.DataFrame(scores)


def study(datasets,fit_fn=fit):
    scores,details,cis=[],[],[]
    for name,d in datasets.items():
        result,rows,ratio=experiment(d,fit_fn)
        print(name,"uniform discount",round(100*ratio,2),"%",flush=True)
        scores.append(result)
        details.append(rows)
        cis.append(intervals(rows))
    files=("brown_runs","brown_cases","brown_intervals")
    frames=[pd.concat(parts,ignore_index=True) for parts in (scores,details,cis)]
    for file,df in zip(files,frames):
        df.to_csv(OUT/(file+".csv"),index=False)
    return frames


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    if len(sys.argv)==3:
        for name,path in zip(DATASETS,sys.argv[1:]):
            extract_brown(path,name)
            print("Measured",name,flush=True)
    runs,cases,ci=study({n:prepare(n) for n in DATASETS})
    print(runs.groupby(["dataset","condition"])[["loss","accuracy"]].mean(),ci)

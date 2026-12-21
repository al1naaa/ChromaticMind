"""Independent checks of saved files and live predictions. Run after the notebook."""
import hashlib, base64, io
from PIL import Image, ImageOps
import json
from pathlib import Path
import numpy as np
import pandas as pd
from app import Predictor, ROOT, CLASSES
from train import METHODS, DATASETS, OUT

def class_match(row, key, scores):
    return (np.isclose(sum(scores),1) and min(scores)>=0
            and CLASSES[np.argmax(scores)]==row[key]
            and np.allclose(scores,[row[key+"_"+k] for k in CLASSES]))

def check():
    runs = pd.read_csv(OUT/"brown_runs.csv")
    cases = pd.read_csv(OUT/"brown_cases.csv")
    intervals = pd.read_csv(OUT/"brown_intervals.csv")
    assert len(runs)==30 and len(cases)==6195 and len(intervals)==4
    assert not runs.duplicated(["dataset","condition","seed"]).any()
    for name in DATASETS:
        info = json.loads((OUT/f"{name}.json").read_text())
        meta = pd.read_csv(OUT/f"{name}_split.csv")
        table = pd.read_csv(OUT/f"{name}_predictions.csv")
        with np.load(ROOT/"data"/(name+".npz")) as cache:
            labels = cache["classes"]
            assert list(meta.image) == list(cache["names"])
            assert np.isfinite(cache["whole"]).all()
            assert np.allclose(cache["y"][meta.split=="te"],table[["truth_"+k for k in labels]])
        assert set(info["test"]) == set(METHODS)
        assert meta.groupby("group").split.nunique().max()==1
        assert list(meta.image[meta.split=="te"]) == list(table.image)
        assert info["winner"]==min(info["validation"],key=info["validation"].get)
        for method in METHODS:
            p = table[[method+"_"+k for k in labels]].to_numpy()
            assert (p>=0).all() and np.allclose(p.sum(1),1)
            assert (labels[p.argmax(1)]==table[method]).all()
            cm=pd.crosstab(table.target,table[method]).reindex(index=labels,columns=labels,fill_value=0).to_numpy()
            metrics=info["test"][method]
            tp=cm.diagonal()
            assert np.array_equal(cm,metrics["matrix"])
            expected=[tp.sum()/cm.sum(),(tp/cm.sum(0).clip(min=1)).mean(),
                      (tp/cm.sum(1).clip(min=1)).mean(),(2*tp/(cm.sum(0)+cm.sum(1)).clip(min=1)).mean()]
            assert np.allclose(expected,[metrics[k] for k in ("accuracy","precision","recall","f1")])
        tests = cases[cases.dataset==name]
        scores = runs[runs.dataset==name]
        assert scores.groupby("condition").size().to_dict()=={
            "Original":5, "Brown downweighted":5, "Uniform reduction":5}
        for run in scores.itertuples():
            sample=tests[(tests.seed==run.seed)&(tests.condition==run.condition)]
            assert sorted(sample.image)==sorted(table.image)
            assert sample.coverage.between(0,1).all()
            assert np.isclose(sample.correct.mean(),run.accuracy)
            assert np.isclose(sample.loss.mean(),run.loss)
        assert tests.groupby("image").seed.nunique().eq(5).all()
        means=scores.groupby("condition").loss.mean()
        for pair in intervals[intervals.dataset==name].itertuples():
            assert np.isclose(means["Brown downweighted"]-means[pair.reference],pair.difference,atol=1e-6)
            assert pair.low < pair.difference < pair.high
        print(name, "15 brown runs and paired comparisons OK")
        print(name, len(table),"test records and all four methods OK")
    rows=pd.read_csv(OUT/"film_pairs.csv")
    assert len(rows)==120 and not rows.duplicated(["frame","method"]).any()
    page=(ROOT.parent/"demo/Film_Demo.html").read_text()
    data=json.loads(page.split('<script id="data" type="application/json">')[1].split('</script>')[0])
    assert data["classes"]==CLASSES and data["methods"]==METHODS
    assert len(data["frames"])==30 and {f["id"] for f in data["frames"]}==set(rows.frame)
    for frame in data["frames"]:
        rgb=base64.b64decode(frame["rgb"])
        assert rgb==(ROOT/"film_study"/frame["file"]).read_bytes()
        expected=ImageOps.exif_transpose(Image.open(io.BytesIO(rgb))).convert("RGB").convert("L")
        assert np.array_equal(np.asarray(expected),np.asarray(Image.open(io.BytesIO(base64.b64decode(frame["mono"])))))
        for method in METHODS:
            row=rows[(rows.frame==frame["id"])&(rows.method==method)].iloc[0]
            for key,scores in zip(("color","gray"),frame["pairs"][method]):
                assert class_match(row, key, scores)
    print("Offline demo checked against all 240 probability vectors and 30 image pairs.")
    weights=(ROOT/"assets/resnet18-f37072fd.pth").read_bytes()
    assert hashlib.sha256(weights).hexdigest()=="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    pred=Predictor().predict((ROOT/"film_study/frames/bbb-455.jpg").read_bytes())
    for view,key in [(pred,"color"),(pred["gray"],"gray")]:
        assert set(view["scores"])==set(METHODS)
        for m,p in view["scores"].items():
            row=rows[(rows.frame=="bbb-455")&(rows.method==m)].iloc[0]
            assert np.allclose(p,[row[key+"_"+k] for k in CLASSES],atol=1e-5)
    # Compare paired predictions on the same held-out image groups.
    photos = pd.read_csv(OUT / "Emotion6_predictions.csv")
    full = "Whole-frame ensemble"
    crop = "ResNet18"
    gains = pd.DataFrame({
        "JSD": photos[crop + "_jsd"] - photos[full + "_jsd"],
        "accuracy": (photos[full] == photos.target).astype(int) - (photos[crop] == photos.target).astype(int),
        "count": 1,
    })
    groups = gains.groupby(photos.group).sum().to_numpy()
    rng = np.random.default_rng(2026)
    sample = rng.integers(len(groups), size=(5000, len(groups)))
    totals = groups[sample].sum(axis=1)
    intervals = np.percentile(totals[:, :2] / totals[:, 2:], [2.5, 97.5], axis=0)
    print("95% intervals for JSD reduction and accuracy gain")
    print(intervals.round(5))
    both = photos[(photos[full] == photos.target) & (photos[crop] == photos.target)]
    print("Closer vote shares when both choose correctly:",
          (both[full + "_jsd"] < both[crop + "_jsd"]).sum(), "of", len(both))
    cells=json.loads((ROOT/"ChromaticMind_Study.ipynb").read_text())["cells"]
    code=[c for c in cells if c["cell_type"]=="code"]
    counts = [c["execution_count"] for c in code]
    assert all(isinstance(n, int) for n in counts) and counts == sorted(set(counts))
    assert all(o["output_type"]!="error" for c in code for o in c["outputs"])
    print("Demo matches both views.",len(code),"executed notebook cells OK")

if __name__=="__main__":
    check()

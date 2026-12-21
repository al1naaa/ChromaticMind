"""Paired sensitivity test. The same pixels are evaluated with and without chroma."""
import json
import pandas as pd
import torch
from app import Predictor, ROOT, CLASSES
from train import METHODS, js_rows, OUT


def compare_frames():
    model = Predictor()
    frames = ROOT/"film_study"
    records = []
    for row in json.loads((frames/"manifest.json").read_text()):
        result = model.predict((frames/row["file"]).read_bytes())
        for method in METHODS:
            a,b = [torch.tensor(view["scores"][method]) for view in (result,result["gray"])]
            records.append(dict(film=row["film"], frame=row["id"], method=method,
                color=CLASSES[a.argmax()], gray=CLASSES[b.argmax()], changed=bool(a.argmax()!=b.argmax()),
                jsd=float(js_rows(a[None],b[None])[0]),
                **{"color_"+k:float(x) for k,x in zip(CLASSES,a)},
                **{"gray_"+k:float(x) for k,x in zip(CLASSES,b)}))
    df = pd.DataFrame(records)
    df.to_csv(OUT/"film_pairs.csv", index=False)
    return df


if __name__=="__main__":
    print(compare_frames().groupby("method").agg({"changed":"sum","jsd":"mean"}))

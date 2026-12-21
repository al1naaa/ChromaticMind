"""Train and evaluate four methods independently on each dataset. See SOURCES.md."""
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model import Head
from scene_model import MODEL_NAME, SEEDS, SceneHead

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
METHODS = ["ANFIS", "ResNet18", "Hybrid", MODEL_NAME]
DATASETS = ["Emotion6", "ArtPhoto"]

def partition(hashes,y):
    # Connected components of 64-bit grayscale difference hashes, Hamming distance <= 4.
    roots = list(range(len(hashes)))
    def root(i):
        while roots[i]!=i:
            roots[i]=roots[roots[i]]
            i=roots[i]
        return i
    for i,h in enumerate(hashes):
        for j in range(i):
            if (h^hashes[j]).bit_count()<=4: roots[root(i)]=root(j)
    groups={}
    for i in range(len(hashes)): groups.setdefault(root(i),[]).append(i)
    rng=np.random.default_rng(2026)
    splits=[[],[],[]]
    for label in range(y.shape[1]):
        sets=[items for items in groups.values() if int(y[items].mean(0).argmax())==label]
        rng.shuffle(sets)
        size=sum(map(len,sets))
        totals=[0,0,0]
        for group in sets:
            idx=int(np.argmax(np.array([.7,.15,.15])*size-totals))
            totals[idx]+=len(group)
            splits[idx].extend(group)
    return [torch.tensor(sorted(s)) for s in splits],np.array([root(i) for i in range(len(hashes))])


def prepare(name):
    with np.load(ROOT/"data"/(name+".npz")) as raw:
        names, classes = raw["names"], raw["classes"]
        y, color, crop, whole = (torch.from_numpy(raw[k]) for k in ("y","color","crop","whole"))
        assert len(set(names)) == len(y) and torch.allclose(y.sum(1), torch.ones(len(y)))
        assert all(torch.isfinite(x).all() for x in (y,color,crop,whole))
        (tr,va,te), groups = partition(raw["hashes"].tolist(), y)
    assert len(set(groups[tr])) + len(set(groups[va])) + len(set(groups[te])) == len(set(groups))
    mean, scale = crop[tr].mean(0), crop[tr].std(0).clamp_min(.1)
    center = whole[tr].mean((0,1))
    spread = whole[tr].flatten(0,1).std(0).clamp_min(.05)
    stats = dict(mean=mean, scale=scale, center=center, spread=spread)
    return dict(name=name, names=names, classes=classes, y=y, color=color,
                crop=(crop-mean)/scale, whole=(whole-center)/spread, stats=stats,
                tr=tr, va=va, te=te, groups=groups)


def outliers(d):
    # Fit the fences on the training partition only. Keep all rows.
    x = d["color"][:,:4].numpy()
    q1,q3 = np.percentile(x[d["tr"].numpy()], [25,75], axis=0)
    lo,hi = q1-1.5*(q3-q1), q3+1.5*(q3-q1)
    return (x<lo)|(x>hi), lo, hi


def js_rows(p,q):
    """Jensen-Shannon divergence in nats. Each row is one photograph."""
    p,q = p.clamp_min(1e-10),q.clamp_min(1e-10)
    m = (p+q)/2
    return .5*((p*(p/m).log()).sum(1)+(q*(q/m).log()).sum(1))


def metrics(y,probs):
    k = y.shape[1]
    actual, guess = y.argmax(1), probs.argmax(1)
    cm = torch.bincount(k*actual+guess,minlength=k*k).reshape(k,k)
    tp = cm.diag()
    precision = tp / cm.sum(0).clamp_min(1)
    recall = tp / cm.sum(1).clamp_min(1)
    f1 = 2*tp / (cm.sum(0)+cm.sum(1)).clamp_min(1)
    return dict(accuracy=float(tp.sum()/len(y)), precision=float(precision.mean()),
                recall=float(recall.mean()), f1=float(f1.mean()), jsd=float(js_rows(y,probs).mean()),
                matrix=cm.tolist())


@torch.no_grad()
def predict(net,d,ids):
    net.eval()
    if isinstance(net,SceneHead):
        return net(d["whole"][ids]).softmax(-1).mean(1)
    return net(d["color"][ids],d["crop"][ids]).softmax(1)


def fit(d,method,seed):
    torch.manual_seed(seed)
    tr, va, y = d["tr"], d["va"], d["y"]
    scene = method == MODEL_NAME
    net = SceneHead(y.shape[1]) if scene else Head(method,y.shape[1])
    lr = .00055 if scene else (.015 if method=="ANFIS" else .001)
    optimizer = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.035 if scene else .02)
    best, history = float("inf"), []
    for epoch in range(100 if scene else 180):
        net.train()
        for ids in tr[torch.randperm(len(tr))].split(64):
            if scene:
                view = torch.randint(2,(len(ids),))
                logits = net(d["whole"][ids,view])
            else:
                logits = net(d["color"][ids], d["crop"][ids])
            ce = -(y[ids]*logits.log_softmax(1)).sum(1).mean()
            loss = ce
            if scene and d["name"]=="Emotion6":
                loss = js_rows(y[ids],logits.softmax(1)).mean()+.18*ce
            optimizer.zero_grad()
            loss.backward()
            if scene:
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            optimizer.step()
        q = predict(net,d,va)
        if d["name"]=="Emotion6":
            score = js_rows(y[va],q).mean().item()
        else:
            score = -(y[va]*q.clamp_min(1e-10).log()).sum(1).mean().item()
        history.append(score)
        if score < best:
            best, best_epoch, state = score, epoch, copy.deepcopy(net.state_dict())
        if epoch-best_epoch >= (15 if scene else 20):
            break
    net.load_state_dict(state)
    return net, history


def train_all(d):
    models, curves, val = {}, {}, {}
    for method in METHODS:
        seeds = SEEDS if method==MODEL_NAME else [2026]
        runs = [fit(d,method,s) for s in seeds]
        models[method] = [net for net,h in runs]
        curves[method] = [h for net,h in runs]
        q = torch.stack([predict(net,d,d["va"]) for net,h in runs]).mean(0)
        y = d["y"][d["va"]]
        val[method] = float(js_rows(y,q).mean() if d["name"]=="Emotion6"
                            else -(y*q.clamp_min(1e-10).log()).sum(1).mean())
        print(d["name"],method, "best epochs", [int(np.argmin(h))+1 for net,h in runs],
              "validation", round(val[method],5),flush=True)
    winner = min(val,key=val.get)
    return models, dict(winner=winner,validation=val,curves=curves)


def evaluate(d,models,info):
    OUT.mkdir(exist_ok=True)
    name,te = d["name"],d["te"]
    y, classes = d["y"][te],d["classes"]
    flags,lo,hi = outliers(d)
    meta = pd.DataFrame(dict(image=d["names"],group=d["groups"],flag=flags.any(1)))
    for split in ["tr","va","te"]:
        meta.loc[d[split].numpy(),"split"] = split
    meta.to_csv(OUT/f"{name}_split.csv",index=False)
    pred = meta.iloc[te.numpy()].reset_index(drop=True).copy()
    pred["target"] = classes[y.argmax(1).numpy()]
    for j,label in enumerate(classes):
        pred[f"truth_{label}"] = y[:,j].numpy()
    info["test"] = {}
    states = {}
    for method,heads in models.items():
        q = torch.stack([predict(net,d,te) for net in heads]).mean(0)
        info["test"][method] = metrics(y,q)
        states[method] = [net.state_dict() for net in heads]
        pred[method] = classes[q.argmax(1).numpy()]
        pred[method+"_jsd"] = js_rows(y,q).numpy()
        for j,label in enumerate(classes):
            pred[method+"_"+label] = q[:,j].numpy()
    torch.save(dict(**d["stats"],states=states,winner=info["winner"]), OUT/f"{name}.pt")
    pred.to_csv(OUT/f"{name}_predictions.csv",index=False)
    (OUT/f"{name}.json").write_text(json.dumps(info,indent=2))
    return pred, pd.DataFrame(info["test"]).T.drop(columns="matrix").astype(float)


if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    for name in sys.argv[1:] or DATASETS:
        d = prepare(name)
        models,info = train_all(d)
        print(evaluate(d,models,info)[1])

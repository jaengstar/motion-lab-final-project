"""F06 full-development refit: all 468 videos / 12,026 windows, frozen epoch, last weights.

Mirrors motion-lab-v4.0/fp08/scripts/train.py (setup -> build -> windows -> Adam -> n epochs with
the shuffle generator sha256([seed, epoch])). No validation set, no checkpoint search.

usage: python -m abd.final R 42 [--out models/final]
"""
import argparse, datetime, json, platform, time
from pathlib import Path
import numpy as np
import torch
from abd.base import ROOT, cfg, require, digest, dump, write, development, codehash, CFG_PATH
from abd.data import Windows, loader
from abd.engine import setup, evaluate
from abd.models import build, mode, params

EPOCHS = json.loads((ROOT / "config" / "F06_FINAL_EPOCHS.json").read_text())
FINAL_MODELS = ("K1", "R", "G", "H")


def now():
    return datetime.datetime.now().astimezone().isoformat()


def train_final(name, seed, out):
    require(name in FINAL_MODELS and seed in cfg["training"]["seeds"], "unplanned final model")
    n = EPOCHS["epochs"][name][str(seed)]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stem = "%s-S%d" % (name, seed)
    p = out / (stem + ".pt")
    require(not p.exists(), "final checkpoint already exists: %s" % p)
    start, begin = now(), time.perf_counter()
    setup(seed)
    m = build(name)
    initial = [x.detach().clone() for x in m.parameters()]
    dev = development()
    ds = Windows(mode(name), 0, "train", seed, rows=dev)
    ids = [t[-1] for t in ds.index]
    require(len(dev) == 468 and len(set(ids)) == len(ds) == 12026, "full development windows")
    per_epoch = -(-len(ds) // cfg["training"]["batch"])
    opt = torch.optim.Adam(m.parameters(), lr=cfg["training"]["lr"])
    hist = []
    for e in range(1, n + 1):
        m.train()
        total, seen, b, t = 0.0, set(), 0, time.perf_counter()
        for b, (x, y, _, w) in enumerate(loader(ds, e), 1):
            seen.update(w)
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(m(x), y)
            require(torch.isfinite(loss).item(), "nonfinite loss")
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        require(b == per_epoch and seen == set(ids) and all(torch.isfinite(v).all() for v in m.parameters()))
        hist.append(dict(epoch=e, loss=total / len(ds), steps=b, seconds=time.perf_counter() - t))
    require(all(int(s["step"]) == per_epoch * n for s in opt.state.values()), "Adam updates")
    require(any(not torch.equal(a, b) for a, b in zip(initial, m.parameters())), "weights unchanged")
    train_seconds = time.perf_counter() - begin
    key = dict(model=name, seed=seed, epochs=n, input=mode(name), code=codehash(), config=digest(CFG_PATH),
               epochs_config=digest(ROOT / "config" / "F06_FINAL_EPOCHS.json"), ledger=cfg["data"]["ledger_sha256"],
               torch=str(torch.__version__), numpy=str(np.__version__), python=platform.python_version())
    torch.save(dict(key=key, model=m.state_dict()), p)
    write(out / (stem + "_history.csv"), hist)
    # predictions on the (training) development windows: for reproduction checks only, not an evaluation
    m2 = build(name)
    m2.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"])
    ev = evaluate(m2, ds)
    w = ev.pop("windows")
    np.savez(out / (stem + "_devpred.npz"), wid=np.array([a[1] for a in w]),
             prob=np.array([a[2] for a in w], np.float32), y=np.array([t[3] for t in ds.index]),
             video_id=np.array([r["id"] for r in ev["rows"]]), video_pred=np.array([r["pred"] for r in ev["rows"]]),
             video_prob=np.array([r["prob"] for r in ev["rows"]], np.float64))
    info = dict(key=key, checkpoint=p.name, sha256=digest(p), bytes=p.stat().st_size, parameters=params(m),
                videos=len(dev), windows=len(ds), batches_per_epoch=per_epoch, adam_updates=per_epoch * n,
                train_seconds=train_seconds, start=start, end=now(), last_loss=hist[-1]["loss"],
                history_sha256=digest(out / (stem + "_history.csv")),
                devpred_sha256=digest(out / (stem + "_devpred.npz")),
                dev_fit_video_accuracy=ev["video"]["accuracy"], dev_fit_window_accuracy=ev["window"]["accuracy"],
                note="dev_fit_* are on training data (all development videos); not an independent evaluation")
    dump(out / (stem + ".json"), info)
    print(stem, "epochs", n, "updates", per_epoch * n, "sha256", info["sha256"][:16], "sec", round(train_seconds, 1), flush=True)
    return info


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="F06 full-development refit with the frozen epoch")
    a.add_argument("model", choices=FINAL_MODELS)
    a.add_argument("seed", type=int)
    a.add_argument("--out", default=str(ROOT / "models" / "final"))
    x = a.parse_args()
    train_final(x.model, x.seed, x.out)

"""One training run: model x fold x seed -> runs/<M>-F<f>-S<s>/.

usage: python -m abd.run R,1,42 G,2,123 ...
"""
import datetime, resource, sys, time, platform
import numpy as np
import torch
from abd.base import RUNS, cfg, require, digest, dump, write, development, subset, codehash
from abd.data import Windows
from abd.engine import setup, fit, evaluate
from abd.models import build, mode, params

SEEDS = cfg["training"]["seeds"]


def now():
    return datetime.datetime.now().astimezone().isoformat()


def run(name, fold, seed):
    require(name in cfg["models"] and fold in (1, 2, 3, 4) and seed in SEEDS, "unplanned run")
    p = RUNS / ("%s-F%d-S%d" % (name, fold, seed))
    p.mkdir(parents=True, exist_ok=True)
    status = p / "status.json"
    key = dict(model=name, fold=fold, seed=seed, code=codehash(), config=digest(cfg_path()),
               ledger=cfg["data"]["ledger_sha256"], torch=str(torch.__version__), numpy=str(np.__version__),
               python=platform.python_version())
    if status.exists():
        import json
        old = json.loads(status.read_text())
        if old.get("state") == "complete" and old["key"] == key:
            for f, h in old["hashes"].items():
                require(digest(p / f) == h, "run artifact changed")
            print(p.name, "already complete", flush=True)
            return
    tic = time.perf_counter()
    meta = dict(key=key, start=now(), state="running")
    dump(status, meta)
    reads = []
    allowed = {r["id"] for r in development()}
    setup(seed)
    train = Windows(mode(name), fold, "train", seed, reads)
    val = Windows(mode(name), fold, "val", seed, reads)
    for role, ds in (("train", train), ("val", val)):
        meta[role] = [len(ds.rows), len(ds)]
    require(len(reads) == len(train.rows) + len(val.rows) and set(reads) <= allowed)
    m, state = fit(name, seed, train, val)
    hist = state["history"]
    require(len(hist) == 30 and state["best_epoch"] == 1 + int(np.argmax([h["val_macro_f1"] for h in hist])))
    torch.save(dict(key=key, epoch=state["best_epoch"], model=state["best_model"]), p / "selected.pt")
    torch.save(dict(key=key, epoch=30, model=state["final_model"]), p / "final.pt")
    model = build(name)
    model.load_state_dict(torch.load(p / "selected.pt", map_location="cpu", weights_only=True)["model"])
    v = evaluate(model, val)
    require(v["video"]["macro_f1"] == state["best"], "selected checkpoint does not reproduce validation")
    v.pop("windows")
    dump(p / "validation.json", v)
    write(p / "history.csv", hist)
    ds = Windows(mode(name), fold, "oof", seed, reads)
    meta["oof"] = [len(ds.rows), len(ds)]
    require(set(reads) == allowed and len(reads) == 468, "every development video read exactly once")
    out = evaluate(model, ds)
    w = out.pop("windows")
    require([a[1] for a in w] == [r[-1] for r in ds.index] and out["video"]["coverage"] == 1)
    np.savez(p / "windows.npz", wid=np.array([a[1] for a in w]),
             prob=np.array([a[2] for a in w], np.float32), y=np.array([r[3] for r in ds.index]))
    out.update(key=key, history=hist, best_epoch=state["best_epoch"], parameters=params(model))
    dump(p / "oof.json", out)
    files = ["selected.pt", "final.pt", "validation.json", "history.csv", "windows.npz", "oof.json"]
    meta.update(state="complete", end=now(), seconds=time.perf_counter() - tic,
                rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576,
                reads=len(reads), sealed_reads=0, best_epoch=state["best_epoch"],
                hashes={f: digest(p / f) for f in files})
    dump(status, meta)
    print(p.name, "complete", round(meta["seconds"], 1), "best_epoch", state["best_epoch"],
          "oof_mf1", round(out["video"]["macro_f1"], 4), flush=True)


def cfg_path():
    from abd.base import CFG_PATH
    return CFG_PATH


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        n, f, s = arg.split(",")
        run(n, int(f), int(s))

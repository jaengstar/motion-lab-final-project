"""Training/evaluation. Mirrors fp05/scripts/engine.py (setup, fit, evaluate) and the FP-06
worker; adds per-epoch internal-validation loss (no RNG use)."""
import copy, random, time
import numpy as np
import torch
from abd.base import cfg, require
from abd.data import loader
from abd.metrics import aggregate, oof, stats, matrix
from abd.models import build

T = cfg["training"]


def setup(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def evaluate(m, ds):
    m.eval()
    w, ys, ps = [], [], []
    loss_sum = 0.0
    begin = time.perf_counter()
    for x, y, ids, wids in loader(ds):
        logits = m(x)
        prob = logits.softmax(1).cpu().numpy()
        require(prob.shape == (len(y), 4), "output size")
        loss_sum += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
        for a, i, j, p in zip(y.tolist(), ids, wids, prob):
            ok = np.isfinite(p).all()
            w.append((i, j, p.tolist()))
            ys.append(a)
            ps.append(int(p.argmax()) if ok else -1)
    require(len(w) == len(ds))
    rows = aggregate(ds.rows, w)
    return dict(rows=rows, video=oof(ds.rows, rows), window=stats(matrix(ys, ps)),
                loss=loss_sum / max(1, len(ds)), seconds=time.perf_counter() - begin, windows=w)


def fit(name, seed, train, val, epochs=T["epochs"], hooks=None):
    setup(seed)
    m = build(name)
    init = copy.deepcopy(m.state_dict())
    opt = torch.optim.Adam(m.parameters(), lr=T["lr"])
    state = dict(epoch=0, best=-1.0, history=[])
    batches_expected = -(-len(train) // T["batch"])
    for epoch in range(1, epochs + 1):
        m.train()
        start = time.perf_counter()
        loss_total, batches = 0.0, 0
        for x, y, _, _ in loader(train, epoch):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(m(x), y)
            require(torch.isfinite(loss).item(), "nonfinite training loss")
            loss.backward()
            opt.step()
            loss_total += loss.item() * len(y)
            batches += 1
        elapsed = time.perf_counter() - start
        require(batches == batches_expected, "batch count")
        result = evaluate(m, val)
        require(result["video"]["coverage"] == 1, "validation coverage")
        v = result["video"]["macro_f1"]
        if v > state["best"]:  # first maximum; ties keep the earliest epoch
            state.update(best=v, best_epoch=epoch, best_model=copy.deepcopy(m.state_dict()))
        state["history"].append(dict(
            epoch=epoch, loss=loss_total / len(train), val_loss=result["loss"], val_macro_f1=v,
            val_accuracy=result["video"]["accuracy"], train_seconds=elapsed,
            val_seconds=result["seconds"], batches=batches))
        state.update(epoch=epoch)
    require(all(torch.isfinite(t).all() for t in m.state_dict().values()))
    require(any(not torch.equal(a, b) for a, b in zip(init.values(), m.state_dict().values())), "weights unchanged")
    require(all(int(t["step"]) == epochs * batches_expected for t in opt.state_dict()["state"].values()))
    state["final_model"] = copy.deepcopy(m.state_dict())
    m.load_state_dict(state["best_model"])
    return m, state

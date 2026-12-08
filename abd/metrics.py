"""Video/window metrics. Copied from motion-lab-v4.0/fp05/scripts/metrics.py (FP-05 frozen)
without change in arithmetic, so FP-06 numbers are reproduced exactly.

Two additions, both inactive on development data:
- aggregate() skips windows passed as None (input geometry invalid; new-evaluation policy for
  G/H) and reports used/excluded counts; a video with no usable window has no prediction.
- score() iterates groups in sorted order (FP-06 audit noted 1e-16 set-order noise).
"""
import numpy as np
from abd.base import require


def matrix(y, p):
    m = np.zeros((4, 5), int)
    for a, b in zip(y, p):
        require(a in range(4) and b in range(-1, 4), "label")
        m[a, b if b >= 0 else 4] += 1
    return m


def stats(m):
    tp = m[:, :4].diagonal()
    a = m.sum(1)
    b = m[:, :4].sum(0)
    pr = tp / np.maximum(1, b)
    re = tp / np.maximum(1, a)
    f = 2 * tp / np.maximum(1, a + b)
    return dict(cm=m.tolist(), accuracy=float(tp.sum() / max(1, m.sum())),
                macro_f1=float(f.mean()), precision=pr.tolist(), recall=re.tolist(), f1=f.tolist())


def score(y, p, g):
    require(len(y) == len(p) == len(g) and len(y) > 0)
    m = matrix(y, p)
    r = stats(m)
    c = m.copy()
    c[:, 4] = 0
    r.update(
        coverage=float(c.sum() / m.sum()),
        conditional=stats(c) if c.sum() else None,
        conditional_accuracy=float(c.trace() / c.sum()) if c.sum() else None,
        group_accuracy=float(np.mean([np.mean([a == b for a, b, h in zip(y, p, g) if h == j])
                                      for j in sorted(set(g))])),
    )
    return r


def aggregate(rows, windows):
    by = {r["id"]: [] for r in rows}
    seen = set()
    for i, w, prob in windows:
        require(i in by and w not in seen and w.startswith(i + "@"), "foreign or repeated window")
        seen.add(w)
        by[i].append(prob)
    out = []
    for r in rows:
        i = r["id"]
        ps = [p for p in by[i] if p is not None]
        n = int(r["n"])
        reason = ""
        if n == 0:
            reason = "no_window"
        elif len(ps) == 0:
            reason = "no_valid_window"
        elif len(by[i]) != n:
            reason = "incomplete"
        elif any(np.shape(p) != (4,) or not np.isfinite(p).all() or min(p) < 0
                 or not np.isclose(sum(p), 1, atol=1e-5) for p in ps):
            reason = "invalid_output"
        prob = None if reason else np.mean(ps, axis=0).tolist()
        out.append(dict(id=i, y=int(r["y"]), group=r["group"],
                        pred=-1 if reason else int(np.argmax(prob)), prob=prob, reason=reason,
                        used=len(ps), excluded=len(by[i]) - len(ps)))
    return out


def index(rows):
    d = {r["id"]: r for r in rows}
    require(len(d) == len(rows), "duplicate OOF")
    return d


def oof(expected, rows):
    a = index(expected)
    b = index(rows)
    require(set(a) == set(b), "missing OOF")
    for i, r in b.items():
        require(int(a[i]["y"]) == r["y"] and a[i]["group"] == r["group"])
    return score(*[[r[k] for r in rows] for k in ["y", "pred", "group"]])


def paired(left, right, reps=10000, seed=404, groups_rows=None):
    """FP-05 connected-group paired bootstrap of seed-mean accuracy and macro-F1 differences."""
    require(set(left) == set(right) and len(left) > 0)
    ref = index(next(iter(left.values())))
    groups = sorted({r["group"] for r in ref.values()})
    table = []
    for side in (left, right):
        arr = []
        for s in sorted(left):
            d = index(side[s])
            require(d.keys() == ref.keys())
            for i in d:
                require((d[i]["group"], d[i]["y"]) == (ref[i]["group"], ref[i]["y"]))
            arr.append([matrix([r["y"] for r in d.values() if r["group"] == g],
                               [r["pred"] for r in d.values() if r["group"] == g]) for g in groups])
        table.append(arr)
    a = np.array(table)
    rng = np.random.default_rng(seed)

    def diff(w):
        m = np.einsum("bg,tsgij->tsbij", w, a)
        tp = m.diagonal(axis1=-2, axis2=-1)
        acc = tp.sum(-1) / m.sum((-2, -1))
        f = (2 * tp / np.maximum(1, m.sum(-1) + m.sum(-2)[..., :4])).mean(-1)
        return np.stack([(z[0] - z[1]).mean(0) for z in (acc, f)], axis=-1)

    w = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=reps)
    return dict(metrics=["accuracy", "macro_f1"],
                difference=diff(np.ones((1, len(groups)), int))[0].tolist(),
                ci95=np.quantile(diff(w), [0.025, 0.975], axis=0).tolist())

"""Frozen-model inference on extracted coordinates (evaluation path; no training, no selection).

- Loads only the 12 checkpoints listed in docs/F06_FINAL_MODEL_INVENTORY.csv, after checking the
  file SHA-256 and the stored key (model, seed, epochs). Nothing else can be loaded.
- CPU, 1 thread, deterministic algorithms (bit-reproducible, F06-C/D).
- Windows: 30 contiguous detected ticks, stride 15 (abd.video.starts), batches of 16 in start
  order, softmax per window, video = mean of window probabilities (float64), argmax.
- Invalid input policy (F02_FEATURE_SPEC 4): raw non-finite -> the window is invalid for every
  model; geometry-invalid frame -> the window is not used by G and H (counted). A video with no
  usable window has no prediction (pred -1, stays in the denominator as an error).
"""
import csv
import numpy as np
import torch
from abd.base import ROOT, require, digest
from abd.features import frame_input
from abd.models import build, mode, params
from abd.video import WINDOW, starts as window_starts

INVENTORY = ROOT / "docs" / "F06_FINAL_MODEL_INVENTORY.csv"
FROZEN = ("K1", "R", "G", "H")
SEEDS = (42, 123, 2026)
OFFICIAL = ("R", 42)
BATCH = 16


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def inventory():
    with open(INVENTORY, encoding="utf-8-sig", newline="") as f:
        rows = {(r["model"], int(r["seed"])): r for r in csv.DictReader(f)}
    require(set(rows) == {(m, s) for m in FROZEN for s in SEEDS}, "inventory must list the 12 frozen models")
    return rows


def load(name, seed, inv=None):
    inv = inv or inventory()
    r = inv[(name, seed)]
    p = ROOT / r["checkpoint"]
    require(p.is_file() and digest(p) == r["sha256"], "frozen checkpoint hash mismatch: %s-S%d" % (name, seed))
    obj = torch.load(p, map_location="cpu", weights_only=True)
    k = obj["key"]
    require((k["model"], k["seed"], k["epochs"], k["input"]) == (name, seed, int(r["epochs"]), mode(name)),
            "checkpoint key mismatch")
    m = build(name)
    m.load_state_dict(obj["model"], strict=True)
    require(params(m) == int(r["parameters"]), "parameter count")
    return m.eval()


def load_all():
    inv = inventory()
    return {(m, s): load(m, s, inv) for m in FROZEN for s in SEEDS}


def windows(ids, raw):
    """Window starts and their row offsets in raw (rows = detected ticks)."""
    ids = np.asarray(ids)
    st = np.asarray(window_starts(ids), np.int64)
    pos = np.searchsorted(ids, st)
    if len(st):
        require(np.array_equal(ids[pos[:, None] + np.arange(WINDOW)], st[:, None] + np.arange(WINDOW)), "window ticks")
    return st, pos


@torch.inference_mode()
def predict(model, name, ids, raw):
    """-> dict(windows=[(start, prob|None, reason)], used, excluded, prob, pred)."""
    st, pos = windows(ids, raw)
    x, ok = frame_input(mode(name), raw)
    finite = np.isfinite(raw).all(1)
    keep, rows = [], []
    for s, a in zip(st, pos):
        if not finite[a:a + WINDOW].all():
            rows.append([int(s), None, "raw_nonfinite"])
        elif not ok[a:a + WINDOW].all():
            rows.append([int(s), None, "geometry_invalid"])
        else:
            rows.append([int(s), None, ""])
            keep.append(len(rows) - 1)
    if keep:
        X = torch.stack([torch.as_tensor(x[pos[j]:pos[j] + WINDOW]) for j in keep])
        probs = torch.cat([model(b).softmax(1) for b in X.split(BATCH)]).numpy()
        require(probs.shape == (len(keep), 4) and np.isfinite(probs).all(), "probabilities")
        for j, p in zip(keep, probs):
            rows[j][1] = p
    ps = [r[1] for r in rows if r[1] is not None]
    prob = np.mean(ps, axis=0) if ps else None   # same call as abd.metrics.aggregate
    return dict(windows=rows, used=len(ps), excluded=len(rows) - len(ps), total=len(rows),
                prob=None if prob is None else prob.tolist(),
                pred=int(np.argmax(prob)) if ps else -1,
                reason="" if ps else ("no_window" if not rows else "no_valid_window"))

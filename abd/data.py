"""Development windows. Mirrors fp05/scripts/data.py ordering: ledger row order, then window
start order inside each video; window key = "<id>@<start tick>"."""
import hashlib, json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from abd.base import DEV, cfg, require, guard, digest, subset
from abd.features import frame_input

W = cfg["window"]


def stable(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:8], "big")


def load_video(row, reads=None):
    p = guard(DEV / (row["id"] + ".npz"))
    require(not p.is_symlink() and p.parent == DEV.resolve() and digest(p) == row["cache"], "unapproved cache")
    if reads is not None:
        reads.append(row["id"])
    with np.load(p, allow_pickle=False) as z:
        raw, ids, starts = z["raw"], z["ids"], z["starts"]
    require(raw.dtype == np.float32 and raw.shape == (len(ids), 99) and np.isfinite(raw).all())
    require(len(starts) == int(row["n"]) and np.all(np.diff(ids) > 0))
    pos = np.searchsorted(ids, starts)
    if len(starts):
        require(np.array_equal(ids[pos[:, None] + np.arange(W)], starts[:, None] + np.arange(W)), "window ticks")
    return raw, ids, starts, pos


class Windows(Dataset):
    """Per-video frame inputs are computed once from raw, windows are row slices of them."""

    def __init__(self, mode, fold, role, seed, reads=None, rows=None):
        self.rows = rows if rows is not None else subset(fold, role)
        self.mode, self.seed, self.epoch = mode, seed, None
        self.data, self.index = [], []
        for r in self.rows:
            raw, ids, starts, pos = load_video(r, reads)
            x, ok = frame_input(mode, raw)
            for a, t in zip(pos, starts):
                require(ok[a:a + W].all(), "invalid development geometry %s@%d" % (r["id"], t))
            self.data.append(torch.from_numpy(np.ascontiguousarray(x)))
            for a, t in zip(pos, starts):
                self.index.append((len(self.data) - 1, int(a), r["id"], int(r["y"]), "%s@%d" % (r["id"], t)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, j):
        b, start, i, y, wid = self.index[j]
        return self.data[b][start:start + W], y, i, wid


def loader(ds, epoch=None):
    ds.epoch = epoch
    return DataLoader(ds, batch_size=cfg["training"]["batch"], shuffle=epoch is not None,
                      generator=torch.Generator().manual_seed(stable(ds.seed, epoch)), num_workers=0)

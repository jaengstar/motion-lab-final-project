"""Ten per-frame geometry features (F02_FEATURE_SPEC.md, frozen).

The same function is used for training windows and for any later inference.
Input: (T, 99) MediaPipe world coordinates (x, -y, z) per joint.
Output: (T, 10) float32 features and (T,) bool validity. Invalid frames are NaN.
"""
import numpy as np

ANGLES = ((11, 13, 15), (12, 14, 16), (13, 11, 23), (14, 12, 24),
          (11, 23, 25), (12, 24, 26), (23, 25, 27), (24, 26, 28))
WRISTS = (15, 16)
NAMES = ("elbow_L", "elbow_R", "shoulder_L", "shoulder_R", "hip_L", "hip_R",
         "knee_L", "knee_R", "wrist_height_L", "wrist_height_R")
EPS = 1e-6  # metres; vectors this short make the feature undefined


def geometry(raw):
    x = np.asarray(raw)
    if x.ndim != 2 or x.shape[1] != 99:
        raise ValueError("expected (T, 99) coordinates")
    p = x.astype(np.float64).reshape(len(x), 33, 3)
    valid = np.isfinite(p).all(axis=(1, 2))
    p = np.where(valid[:, None, None], p, 0.0)
    out = np.empty((len(x), 10), np.float64)
    for c, (a, b, d) in enumerate(ANGLES):
        u = p[:, a] - p[:, b]
        v = p[:, d] - p[:, b]
        nu = np.linalg.norm(u, axis=1)
        nv = np.linalg.norm(v, axis=1)
        ok = (nu > EPS) & (nv > EPS)
        valid &= ok
        cos = np.einsum("ij,ij->i", u, v) / np.where(ok, nu * nv, 1.0)
        out[:, c] = np.arccos(np.clip(cos, -1.0, 1.0)) / np.pi
    S = (p[:, 11] + p[:, 12]) / 2
    P = (p[:, 23] + p[:, 24]) / 2
    axis = S - P
    n2 = np.einsum("ij,ij->i", axis, axis)
    ok = np.sqrt(n2) > EPS
    valid &= ok
    for c, w in enumerate(WRISTS):
        out[:, 8 + c] = np.einsum("ij,ij->i", p[:, w] - P, axis) / np.where(ok, n2, 1.0)
    out[~valid] = np.nan
    return out.astype(np.float32), valid


def e02(raw):
    """K1 input: per frame, subtract min(y of joints 31, 32) from every y, clamp at 0.

    float32 torch arithmetic, bit-identical to the stored FP-05 e02 arrays (468/468).
    """
    import torch
    x = torch.as_tensor(np.asarray(raw, np.float32)).clone()
    y = x[:, 1::3]
    y.sub_(torch.minimum(y[:, 31], y[:, 32])[:, None]).clamp_min_(0)
    return x.numpy()


FRAME_DIM = {"e02": 99, "raw": 99, "geo": 10, "raw+geo": 109}


def frame_input(mode, raw):
    """Per-frame model input for a video or a window. Returns (array float32, valid bool)."""
    raw = np.asarray(raw, np.float32)
    finite = np.isfinite(raw).all(1)
    if mode == "raw":
        return raw.copy(), finite
    if mode == "e02":
        return e02(raw), finite
    g, ok = geometry(raw)
    if mode == "geo":
        return g, ok
    if mode == "raw+geo":
        return np.concatenate([raw, g], 1), ok
    raise ValueError(mode)


def window_input(mode, raw_window):
    """Inference path: one 30-frame window of raw coordinates -> model input (30, D)."""
    x, ok = frame_input(mode, raw_window)
    return x, bool(ok.all())

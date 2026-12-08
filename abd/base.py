"""Paths, integrity helpers and the frozen experiment config.

Development code reads only FINAL_ABD/data. Any path under sealed_test/ (or a
locked/holdout ledger) is refused before it is opened.
"""
import csv, json, hashlib, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DEV = DATA / "dev"
LEDGER = DATA / "development.csv"
RUNS = ROOT / "runs"
CFG_PATH = ROOT / "config" / "F02_EXPERIMENT_CONFIG.json"
cfg = json.loads(CFG_PATH.read_text())
FORBIDDEN = tuple(cfg["data"]["forbidden_paths"])
CLASSES = cfg["classes"]


def require(x, msg="integrity failure"):
    if not x:
        raise ValueError(msg)


def guard(p):
    """Refuse anything outside FINAL_ABD/data or naming a sealed/locked set."""
    t = Path(p).resolve()
    require(not any(part in FORBIDDEN for part in t.parts), "sealed/locked path refused: %s" % t)
    require(DATA in t.parents, "path outside FINAL_ABD/data refused: %s" % t)
    return t


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    t = Path(p).resolve()
    require(not any(part in FORBIDDEN for part in t.parts), "sealed/locked path refused: %s" % t)
    with open(t, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p, rs):
    rs = list(rs)
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


def dump(p, x):
    p = Path(p)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    t.replace(p)


def development():
    require(digest(guard(LEDGER)) == cfg["data"]["ledger_sha256"], "ledger hash mismatch")
    rows = read(LEDGER)
    require(len(rows) == 468 and sum(int(r["n"]) for r in rows) == 12026, "ledger size")
    return rows


def subset(fold, role):
    require(fold in (1, 2, 3, 4) and role in ("train", "val", "oof"), "forbidden role")
    return [r for r in development() if r["g%d" % fold] == role]


def codehash():
    return hashlib.sha256("".join(
        str(p.relative_to(ROOT)) + digest(p) for p in sorted((ROOT / "abd").glob("*.py"))
    ).encode()).hexdigest()

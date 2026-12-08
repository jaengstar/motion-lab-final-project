"""Aggregation rules for the new 30-video evaluation (F02_TEST_PROTOCOL 4, F06 decisions).

Units, each with correct / denominator:
  all 30 (Macro-F1 primary, 4x5 confusion incl. no-prediction column)
  standing 24 (seated excluded) | seated Press 6 (count, recall, error direction; no Macro-F1)
  view 10 each | place 15 each | place x view cells of 5 (counts only)
Per model x seed, then a 3-seed summary (mean, SD, min, max of Macro-F1; judgments counted as
judgments: 3 x 30 = 90 per model, never as 90 independent videos; per-video correct-in-k-seeds).
Pairwise discordant videos (one model right, the other wrong) per seed. Excluded G/H windows and
no-prediction counts. Quality (D') records never change a prediction.
"""
import re
from collections import Counter
from pathlib import Path
import numpy as np
from abd.metrics import matrix, stats

NAME = re.compile(r"^ABD30_T(\d{2})_(HOME|GYM)_(SQ|CU|PS|PT|EX)_(F|D|S)$")
TRUTH = {"SQ": 0, "CU": 1, "PS": 2, "PT": 2, "EX": 3}
VIEW = {"F": "front", "D": "diagonal", "S": "side"}
SHORT = ["Squat", "Curl", "Press", "Ext"]


def parse(stem):
    m = NAME.match(stem)
    if not m:
        raise ValueError("evaluation file name does not follow ABD30_Txx_PLACE_EX_VIEW: %s" % stem)
    t, place, ex, v = m.groups()
    return dict(video=stem, shot="T" + t, place=place, code=ex, y=TRUTH[ex], view=VIEW[v],
                seated=ex == "PT", posture="seated" if ex == "PT" else "standing")


def counts(rows):
    return sum(r["pred"] == r["y"] for r in rows), len(rows)


def unit(rows, macro=True):
    c, n = counts(rows)
    d = dict(correct=c, n=n, accuracy=c / n if n else None,
             no_prediction=sum(r["pred"] == -1 for r in rows))
    if macro:
        s = stats(matrix([r["y"] for r in rows], [r["pred"] for r in rows]))
        d.update(macro_f1=s["macro_f1"], recall=s["recall"], cm=s["cm"])
    return d


def per_run(meta, preds):
    """meta: {video: parse()}; preds: [dict(model, seed, video, pred, used, excluded)] -> table rows."""
    out = []
    runs = sorted({(p["model"], p["seed"]) for p in preds})
    for m, s in runs:
        rows = [dict(meta[p["video"]], pred=p["pred"], used=p["used"], excluded=p["excluded"])
                for p in preds if (p["model"], p["seed"]) == (m, s)]
        assert len({r["video"] for r in rows}) == len(rows) == len(meta), "every video exactly once"
        def add(unit_name, sel, macro=True):
            u = unit(sel, macro)
            out.append(dict(model=m, seed=s, unit=unit_name, correct=u["correct"], n=u["n"],
                            accuracy=u["accuracy"], macro_f1=u.get("macro_f1"),
                            no_prediction=u["no_prediction"],
                            excluded_windows=sum(r["excluded"] for r in sel),
                            used_windows=sum(r["used"] for r in sel)))
        add("all", rows)
        add("standing", [r for r in rows if not r["seated"]])
        seated = [r for r in rows if r["seated"]]
        add("seated_press", seated, macro=False)
        for v in ("front", "diagonal", "side"):
            add("view:" + v, [r for r in rows if r["view"] == v])
        for p in ("HOME", "GYM"):
            add("place:" + p, [r for r in rows if r["place"] == p])
        for p in ("HOME", "GYM"):
            for v in ("front", "diagonal", "side"):
                add("cell:%s/%s" % (p, v), [r for r in rows if r["place"] == p and r["view"] == v], macro=False)
        for c in range(4):
            add("class:" + SHORT[c], [r for r in rows if r["y"] == c], macro=False)
    return out


def seated_direction(meta, preds):
    out = []
    for m, s in sorted({(p["model"], p["seed"]) for p in preds}):
        got = Counter(("none" if p["pred"] < 0 else SHORT[p["pred"]]) for p in preds
                      if (p["model"], p["seed"]) == (m, s) and meta[p["video"]]["seated"])
        n = sum(got.values())
        out.append(dict(model=m, seed=s, seated_n=n, correct=got["Press"], recall=got["Press"] / n if n else None,
                        to_Squat=got["Squat"], to_Curl=got["Curl"], to_Ext=got["Ext"], no_prediction=got["none"]))
    return out


def seed_summary(table):
    out = []
    keys = sorted({(r["model"], r["unit"]) for r in table})
    for m, u in keys:
        rs = [r for r in table if r["model"] == m and r["unit"] == u]
        f = [r["macro_f1"] for r in rs if r["macro_f1"] is not None]
        out.append(dict(model=m, unit=u, seeds=len(rs),
                        judgments_correct=sum(r["correct"] for r in rs), judgments=sum(r["n"] for r in rs),
                        videos=rs[0]["n"],
                        macro_f1_mean=float(np.mean(f)) if f else None,
                        macro_f1_sd=float(np.std(f, ddof=1)) if len(f) > 1 else None,
                        macro_f1_min=min(f) if f else None, macro_f1_max=max(f) if f else None,
                        correct_by_seed=" ".join(str(r["correct"]) for r in sorted(rs, key=lambda r: r["seed"]))))
    return out


def per_video(meta, preds):
    """Per video and model: how many of the 3 seeds were right (restricted ledger)."""
    out = []
    for v in sorted(meta):
        row = dict(video=v, y=meta[v]["y"], place=meta[v]["place"], view=meta[v]["view"], posture=meta[v]["posture"])
        for m in sorted({p["model"] for p in preds}):
            ps = sorted((p for p in preds if p["model"] == m and p["video"] == v), key=lambda p: p["seed"])
            row[m + "_correct_seeds"] = sum(p["pred"] == meta[v]["y"] for p in ps)
            row[m + "_preds"] = " ".join(("none" if p["pred"] < 0 else SHORT[p["pred"]]) for p in ps)
        out.append(row)
    return out


def discordant(meta, preds, pairs=(("R", "K1"), ("R", "G"), ("R", "H"), ("G", "H"))):
    out = []
    seeds = sorted({p["seed"] for p in preds})
    look = {(p["model"], p["seed"], p["video"]): p["pred"] for p in preds}
    for a, b in pairs:
        for s in seeds:
            only_a = [v for v in sorted(meta) if look.get((a, s, v)) == meta[v]["y"] != look.get((b, s, v))]
            only_b = [v for v in sorted(meta) if look.get((b, s, v)) == meta[v]["y"] != look.get((a, s, v))]
            out.append(dict(pair="%s-%s" % (a, b), seed=s, only_first_correct=len(only_a), only_second_correct=len(only_b),
                            first_videos=" ".join(only_a), second_videos=" ".join(only_b)))
    return out


# --- F07-P1-03: completeness against the shooting plan and the sealed manifest ------------------
MODELS = ("K1", "R", "G", "H")
SEEDS = (42, 123, 2026)
PLAN_CODE = {"Squat": "SQ", "Bicep Curl": "CU", "Shoulder Press": None, "Overhead Triceps Extension": "EX"}


def plan_rows(plan):
    """Expected 30 shots from docs/SHOOTING_MANIFEST_TEMPLATE.csv (frozen plan)."""
    out = {}
    for r in plan:
        m = parse(r["planned_filename"])
        assert m["shot"] == r["shot_id"] and m["place"] == r["place"] and m["code"] == r["condition_code"], r["shot_id"]
        assert {"F": "front", "D": "diagonal", "S": "side"}[r["view"]] == m["view"], r["shot_id"]
        out[m["video"]] = m
    return out


def check_complete(preds, plan, sealed=None, shooting=None, models=MODELS, seeds=SEEDS):
    """Every planned video x model x seed exactly once, nothing else. Raises ValueError with the problems."""
    problems = []
    exp = plan_rows(plan)
    if len(exp) != 30:
        problems.append("plan has %d shots" % len(exp))
    c = {}
    for k in ("place", "view", "code"):
        c[k] = dict(sorted((v, sum(m[k] == v for m in exp.values())) for v in {m[k] for m in exp.values()}))
    if c["place"] != {"GYM": 15, "HOME": 15} or c["view"] != {"diagonal": 10, "front": 10, "side": 10} or \
            c["code"] != {"CU": 6, "EX": 6, "PS": 6, "PT": 6, "SQ": 6}:
        problems.append("plan composition %s" % c)
    if sealed is not None:
        s = {Path(r["file"]).stem for r in sealed}
        if s != set(exp) or len(sealed) != len(exp):
            problems.append("sealed manifest vs plan: missing %s extra %s" % (sorted(set(exp) - s), sorted(s - set(exp))))
    if shooting is not None:
        for r in shooting:
            v = r.get("planned_filename")
            if v not in exp:
                problems.append("shooting record not in plan: %s" % v)
            elif r.get("place") != exp[v]["place"] or r.get("condition_code") != exp[v]["code"]:
                problems.append("shooting record differs from plan: %s" % v)
        if {r.get("planned_filename") for r in shooting} != set(exp):
            problems.append("shooting records do not cover the 30 planned shots")
    keys = [(p["video"], p["model"], int(p["seed"])) for p in preds]
    dup = [k for k, n in Counter(keys).items() if n > 1]
    want = {(v, m, s) for v in exp for m in models for s in seeds}
    have = set(keys)
    if dup:
        problems.append("duplicate rows %s" % dup[:5])
    if have - want:
        problems.append("unexpected rows %s" % sorted(have - want)[:5])
    if want - have:
        problems.append("missing rows %s" % sorted(want - have)[:5])
    if len(keys) != len(want):
        problems.append("rows %d, expected %d" % (len(keys), len(want)))
    if problems:
        raise ValueError("evaluation completeness failed: " + " | ".join(problems))
    return dict(videos=len(exp), combinations=len(models) * len(seeds), rows=len(keys))


# --- F07-P1-04: report tables from the same per-video judgments ------------------------------
COLS = SHORT + ["none"]


def confusion_long(meta, preds):
    out = []
    for m, s in sorted({(p["model"], p["seed"]) for p in preds}):
        rows = [p for p in preds if (p["model"], p["seed"]) == (m, s)]
        cm = matrix([meta[p["video"]]["y"] for p in rows], [p["pred"] for p in rows])
        for a in range(4):
            out.append(dict(model=m, seed=s, true=SHORT[a], **{"pred_" + COLS[b]: int(cm[a, b]) for b in range(5)},
                            row_total=int(cm[a].sum())))
    return out


def class_metrics(meta, preds):
    out = []
    for m, s in sorted({(p["model"], p["seed"]) for p in preds}):
        rows = [p for p in preds if (p["model"], p["seed"]) == (m, s)]
        st = stats(matrix([meta[p["video"]]["y"] for p in rows], [p["pred"] for p in rows]))
        cm = np.array(st["cm"])
        for c in range(4):
            out.append(dict(model=m, seed=s, cls=SHORT[c], support=int(cm[c].sum()), predicted=int(cm[:, c].sum()),
                            tp=int(cm[c, c]), precision=st["precision"][c], recall=st["recall"][c], f1=st["f1"][c],
                            no_prediction=int(cm[c, 4])))
        out.append(dict(model=m, seed=s, cls="ALL", support=int(cm.sum()), predicted=int(cm[:, :4].sum()),
                        tp=int(cm.trace()), precision="", recall="", f1=st["macro_f1"], no_prediction=int(cm[:, 4].sum())))
    return out


def pair_table(meta, preds, pairs=(("R", "K1"), ("R", "G"), ("R", "H"), ("G", "H"), ("K1", "G"), ("K1", "H"))):
    look = {(p["model"], p["seed"], p["video"]): p["pred"] for p in preds}
    out = []
    for a, b in pairs:
        for s in sorted({p["seed"] for p in preds}):
            ok = [(look[(a, s, v)] == meta[v]["y"], look[(b, s, v)] == meta[v]["y"]) for v in sorted(meta)]
            out.append(dict(pair="%s-%s" % (a, b), seed=s, both_correct=sum(x and y for x, y in ok),
                            only_first=sum(x and not y for x, y in ok), only_second=sum(y and not x for x, y in ok),
                            both_wrong=sum(not x and not y for x, y in ok), n=len(ok)))
    return out


def independent_recount(meta, preds, model="R", seed=42):
    """Plain recount without abd.metrics: counts, accuracy, per-class P/R/F1, macro-F1."""
    rows = [p for p in preds if p["model"] == model and p["seed"] == seed]
    n = len(rows)
    tp = {c: 0 for c in range(4)}
    sup = {c: 0 for c in range(4)}
    prd = {c: 0 for c in range(4)}
    for p in rows:
        y, q = meta[p["video"]]["y"], p["pred"]
        sup[y] += 1
        if q in prd:
            prd[q] += 1
        if q == y:
            tp[y] += 1
    f1 = {}
    for c in range(4):
        pr = tp[c] / prd[c] if prd[c] else 0.0
        re = tp[c] / sup[c] if sup[c] else 0.0
        f1[c] = 2 * pr * re / (pr + re) if pr + re else 0.0
    return dict(model=model, seed=seed, n=n, correct=sum(tp.values()), accuracy=sum(tp.values()) / n if n else None,
                macro_f1=sum(f1.values()) / 4, no_prediction=sum(p["pred"] == -1 for p in rows),
                **{"f1_" + SHORT[c]: f1[c] for c in range(4)}, **{"support_" + SHORT[c]: sup[c] for c in range(4)})

"""Evaluation runner: extract once -> 12 frozen models on the same coordinates -> aggregate.

    python -m abd.evaluate extract --set dev   --ids F0096 F0097 --out results/restricted/F06_eval_check/coords
    python -m abd.evaluate extract --set probe --videos A.mov B.mp4 --orientation upright --out DIR
    python -m abd.evaluate infer   --coords DIR --out DIR
    python -m abd.evaluate report  --pred DIR/predictions_video.csv --out DIR [--plan-check]
    python -m abd.evaluate official --out results/restricted/F07/official          (F07 approval only)
    python -m abd.evaluate visualize --set dev|probe --video PATH --coords DIR [--pred CSV] --out DIR
    python -m abd.evaluate visualize --set sealed --video ABD30_Txx_... --coords <official>/coords
                                     --pred <official>/pred/predictions_video.csv --out DIR

Data paths are separated:
  dev     development videos only (ids from data/development.csv, read from the FP-02 source folder);
          used to check that this runner reproduces the development coordinates and predictions.
  probe   test videos for decoding/rotation/visualization checks; refuses sealed/locked/holdout
          paths and evaluation file names (ABD30_*).
  sealed  FINAL_ABD/sealed_test/videos, only through `official` (all approved videos, once, into a new
          folder) and `visualize --set sealed` (one approved video, official coordinates and predictions).
          Refused unless config/F07_APPROVAL.json names the approved technical freeze manifest (all
          entries verify), every F06 freeze entry that it does not supersede still verifies, and the
          approved SEALED_MANIFEST / SHOOTING_MANIFEST hashes match. The gate runs before any sealed
          file is listed or opened; each video is hash-checked before it is read.
Completeness (F07-P1-03): the 30 planned shots (docs/SHOOTING_MANIFEST_TEMPLATE.csv) = SEALED_MANIFEST =
shooting record, and 30 videos x K1/R/G/H x seeds 42/123/2026 = 360 rows, no duplicate, no extra.
Outputs (coordinates, per-video predictions, MP4) are restricted and must stay under results/restricted/.
Offline analysis of recorded files. Not a real-time system.
"""
import argparse, contextlib, csv, datetime, hashlib, json, os, sys
from pathlib import Path
import numpy as np
from abd.base import ROOT, DATA, require, digest, read, write, codehash
from abd import video as V

DEV_VIDEOS = Path(os.environ.get("ABD_DEV_VIDEOS", "dev_videos"))   # development videos are not distributed
SEALED = ROOT / "sealed_test"
SEALED_VIDEOS = SEALED / "videos"
SEALED_MANIFEST = SEALED / "SEALED_MANIFEST.csv"
SHOOTING = SEALED / "SHOOTING_MANIFEST.csv"          # the filled shooting record, copied in at sealing
PLAN = ROOT / "docs" / "SHOOTING_MANIFEST_TEMPLATE.csv"
OFFICIAL = ("R", 42)
APPROVAL = ROOT / "config" / "F07_APPROVAL.json"
FREEZE = ROOT / "docs" / "F06_FREEZE_MANIFEST.sha256"
RESTRICTED = ROOT / "results" / "restricted"
FORBIDDEN = ("sealed_test", "locked", "holdout")
QUALITY_JOINTS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)  # shoulders, elbows, wrists, hips, knees, ankles


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def out_dir(p):
    p = Path(p).resolve()
    require(RESTRICTED.resolve() in p.parents or p == RESTRICTED.resolve(), "outputs must stay under results/restricted/")
    p.mkdir(parents=True, exist_ok=True)
    return p


# --- path policy -----------------------------------------------------------------------------
def dev_videos(ids):
    ledger = {r["id"]: r for r in read(DATA / "development.csv")}
    require(ids, "give development ids")
    out = []
    for i in ids:
        require(i in ledger, "not a development video: %s" % i)
        p = DEV_VIDEOS / (i + ".mp4")
        require(p.is_file(), "missing development video %s" % i)
        out.append((i, p, ledger[i]))
    return out


def probe_videos(paths):
    out = []
    for p in paths:
        t = Path(p).resolve()
        require(not any(x in FORBIDDEN for x in t.parts), "probe refuses sealed/locked/holdout path: %s" % t)
        require(not t.name.upper().startswith("ABD30_"), "probe refuses evaluation file names: %s" % t.name)
        out.append((t.stem, t, None))
    return out


def manifest_entries(path):
    """(sha256, relative path) pairs and '# superseded-f06: <path>' notes of a freeze manifest."""
    pairs, superseded = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("# superseded-f06:"):
            superseded.append(line.split(":", 1)[1].strip())
        if not line.strip() or line.startswith("#"):
            continue
        h, rel = line.split(None, 1)
        pairs.append((h, rel.strip().lstrip("*")))
    return pairs, superseded


def verify_manifest(path, skip=()):
    require(Path(path).is_file(), "freeze manifest missing: %s" % path)
    pairs, superseded = manifest_entries(path)
    bad = [rel for h, rel in pairs if rel not in skip and (not (ROOT / rel).is_file() or digest(ROOT / rel) != h)]
    require(not bad, "freeze manifest mismatch (%s): %s" % (Path(path).name, bad[:5]))
    return pairs, superseded


def verify_freeze():
    """F06 model freeze, unchanged since tag f06-freeze."""
    return verify_manifest(FREEZE)


def sealed_gate():
    """Checked before any sealed file is listed or opened (everything here is outside sealed_test/videos)."""
    require(APPROVAL.is_file(), "F07 not approved: config/F07_APPROVAL.json missing. Sealed videos are not read.")
    a = json.loads(APPROVAL.read_text())
    require(a.get("approved") is True and a.get("stage") == "F07", "F07 approval record invalid")
    tf = ROOT / a.get("technical_freeze", "-")
    require(tf.is_file() and digest(tf) == a.get("technical_freeze_sha256"), "technical freeze not the approved one")
    _, superseded = verify_manifest(tf)
    verify_manifest(FREEZE, skip=set(superseded))          # every F06 entry not explicitly superseded still matches
    require(SEALED_MANIFEST.is_file() and digest(SEALED_MANIFEST) == a.get("sealed_manifest_sha256"),
            "SEALED_MANIFEST missing or not the approved one")
    require(SHOOTING.is_file() and digest(SHOOTING) == a.get("shooting_manifest_sha256"),
            "SHOOTING_MANIFEST missing or not the approved one")
    return a


def _csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:    # base.read refuses sealed paths by design
        return list(csv.DictReader(f))


def sealed_rows():
    sealed_gate()
    rows = _csv(SEALED_MANIFEST)
    require(len({r["file"] for r in rows}) == len(rows), "duplicate file in SEALED_MANIFEST")
    return rows


def sealed_videos():
    """All approved sealed videos, each hash-checked."""
    out = []
    for r in sealed_rows():
        p = SEALED_VIDEOS / r["file"]
        require(p.is_file() and V.sha(p) == r["sha256"], "sealed video hash mismatch: %s" % r["file"])
        out.append((Path(r["file"]).stem, p, r))
    return out


def select_sealed(name):
    """Exactly one approved sealed video, chosen by stem or file name (or its exact path in sealed_test/videos)."""
    rows = sealed_rows()
    n = Path(name)
    if len(n.parts) > 1:
        require(n.resolve().parent == SEALED_VIDEOS.resolve(), "not a file of sealed_test/videos: %s" % name)
    hit = [r for r in rows if n.name in (r["file"], Path(r["file"]).stem)]
    require(len(hit) == 1, "video not in the approved SEALED_MANIFEST: %s" % n.name)
    r = hit[0]
    p = SEALED_VIDEOS / r["file"]
    require(p.is_file() and V.sha(p) == r["sha256"], "sealed video hash mismatch: %s" % r["file"])
    return Path(r["file"]).stem, p, r


def resolve(args):
    if args.set == "dev":
        return dev_videos(args.ids)
    if args.set == "probe":
        return probe_videos(args.videos)
    sealed_gate()
    raise ValueError("sealed videos are extracted only by the `official` command (all 30, fresh folder)")


# --- output folders --------------------------------------------------------------------------
def fresh_dir(p):
    """Official outputs: a new or empty folder, so no earlier run can be mixed in."""
    p = out_dir(p)
    require(not any(p.iterdir()), "official output folder must be new or empty: %s" % p)
    return p


@contextlib.contextmanager
def lock(folder):
    """One process per output folder. A leftover lock means an earlier process did not finish: stop."""
    f = Path(folder) / ".running.lock"
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ValueError("output folder is locked by another or an unfinished process: %s" % f)
    os.write(fd, ("%d %s\n" % (os.getpid(), now())).encode())
    os.close(fd)
    try:
        yield
    finally:
        f.unlink()


def write_rows(p, rows, fields):
    """CSV with a fixed header, also when there is no row (e.g. no window anywhere)."""
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        w.writeheader()
        for r in rows:
            require(set(r) == set(fields), "row fields")
            w.writerow(r)


VIDEO_FIELDS = ("video", "model", "seed", "pred", "reason", "used", "excluded", "total", "p0", "p1", "p2", "p3",
                "max_prob", "window_agreement")
WINDOW_FIELDS = ("video", "model", "seed", "start", "reason", "p0", "p1", "p2", "p3")
QUALITY_FIELDS = ("video", "sampled_ticks", "detected", "detected_ratio", "vis12_mean", "in_frame_ratio", "windows",
                  "nonfinite_world_frames", "nonfinite_image_frames", "nonfinite_visibility_frames")


# --- extract ---------------------------------------------------------------------------------
def extract_one(stem, path, out, orientation, frame_count, setname, expect_sha=None):
    target = out / (stem + ".npz")
    require(not target.exists(), "coordinates already extracted once: %s" % target.name)
    d = V.extract(path, orientation, frame_count)
    info = d.pop("info")
    if expect_sha is not None:
        require(info["sha256"] == expect_sha, "video changed since sealing: %s" % stem)
    np.savez(target, **d)
    info.update(video=stem, set=setname, sampled_ticks=int(len(d["sampled"])), detected=int(len(d["ids"])),
                windows=int(len(d["starts"])), npz_sha256=digest(target), extracted_at=now())
    info.pop("nonfinite_world_tick_list", None) if not info.get("nonfinite_world_ticks") else None
    (out / (stem + ".json")).write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print("%s ticks %d detected %d windows %d rot %s nonfinite %d" % (stem, info["sampled_ticks"], info["detected"],
          info["windows"], info["rotation_meta"], info["nonfinite_world_ticks"]), flush=True)
    return info


def cmd_extract(args):
    items = resolve(args)
    out = out_dir(args.out)
    with lock(out):
        log = [extract_one(stem, path, out, args.orientation, args.frame_count, args.set) for stem, path, _ in items]
        write(out / "extraction_log.csv", [{k: v for k, v in r.items() if k != "nonfinite_world_tick_list"} for r in log])
        (out / "extraction_settings.json").write_text(json.dumps(dict(settings=V.SETTINGS, code=codehash(), set=args.set), indent=1))


def load_coords(p):
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    require(d["raw"].shape == (len(d["ids"]), 99) and d["vis"].shape == (len(d["ids"]), 33)
            and d["img"].shape == (len(d["ids"]), 33, 2) and np.array_equal(d["starts"], V.starts(d["ids"])),
            "coordinate file")
    return d


def coords_for(coords, stem, video_sha=None):
    """Coordinate file of one video, checked against its extraction record (and the video hash)."""
    npz, js = Path(coords) / (stem + ".npz"), Path(coords) / (stem + ".json")
    require(npz.is_file() and js.is_file(), "coordinates missing for %s" % stem)
    info = json.loads(js.read_text())
    require(digest(npz) == info["npz_sha256"], "coordinate file changed after extraction: %s" % stem)
    if video_sha is not None:
        require(info["sha256"] == video_sha, "coordinates were extracted from another file: %s" % stem)
    return load_coords(npz), info


def quality(d):
    n = len(d["sampled"])
    q = list(QUALITY_JOINTS)
    k = len(d["ids"])
    vis = d["vis"][:, q] if k else np.zeros((0, len(q)))
    img = d["img"][:, q] if k else np.zeros((0, len(q), 2))
    fv = np.isfinite(vis)
    fi = np.isfinite(img).all(-1)
    inside = ((img >= 0) & (img <= 1)).all(-1) & fi
    return dict(sampled_ticks=n, detected=k, detected_ratio=k / n if n else 0.0,
                vis12_mean=float(vis[fv].mean()) if fv.any() else "",
                in_frame_ratio=float(inside[fi].mean()) if fi.any() else "",
                windows=int(len(d["starts"])),
                nonfinite_world_frames=int((~np.isfinite(d["raw"]).all(1)).sum()) if k else 0,
                nonfinite_image_frames=int((~np.isfinite(d["img"]).all((1, 2))).sum()) if k else 0,
                nonfinite_visibility_frames=int((~np.isfinite(d["vis"]).all(1)).sum()) if k else 0)


# --- infer -----------------------------------------------------------------------------------
def run_inference(coords, out, video_sha=None):
    """coords: {stem: coordinate dict}. Writes the three prediction tables with fixed headers."""
    from abd import infer as I
    I.setup()
    models = I.load_all()
    inv = I.inventory()
    vrows, wrows, qrows = [], [], []
    for stem in sorted(coords):
        d = coords[stem]
        qrows.append(dict(video=stem, **quality(d)))
        for (m, s), net in models.items():
            r = I.predict(net, m, d["ids"], d["raw"])
            agree = [int(np.argmax(w[1])) == r["pred"] for w in r["windows"] if w[1] is not None]
            vrows.append(dict(video=stem, model=m, seed=s, pred=r["pred"], reason=r["reason"],
                              used=r["used"], excluded=r["excluded"], total=r["total"],
                              **{"p%d" % c: (r["prob"][c] if r["prob"] else "") for c in range(4)},
                              max_prob=max(r["prob"]) if r["prob"] else "",
                              window_agreement=float(np.mean(agree)) if agree else ""))
            for st, p, why in r["windows"]:
                wrows.append(dict(video=stem, model=m, seed=s, start=st, reason=why,
                                  **{"p%d" % c: ("" if p is None else float(p[c])) for c in range(4)}))
    write_rows(out / "predictions_video.csv", vrows, VIDEO_FIELDS)
    write_rows(out / "predictions_window.csv", wrows, WINDOW_FIELDS)
    write_rows(out / "quality.csv", qrows, QUALITY_FIELDS)
    (out / "inference_run.json").write_text(json.dumps(dict(
        at=now(), code=codehash(), videos=sorted(coords), video_sha256=video_sha or {},
        models={"%s-S%d" % k: inv[k]["sha256"] for k in models}, threads=1, deterministic=True, batch=I.BATCH,
        judgments=len(vrows), windows=len(wrows)), indent=1))
    print("videos %d judgments %d windows %d" % (len(coords), len(vrows), len(wrows)))
    return vrows


def cmd_infer(args):
    src = Path(args.coords).resolve()
    require(not any(x in FORBIDDEN for x in src.parts), "sealed coordinates are used only by the `official` command")
    out = out_dir(args.out)
    files = sorted(src.glob("*.npz"))
    require(files, "no coordinates")
    with lock(out):
        run_inference({f.stem: load_coords(f) for f in files}, out)


# --- report ----------------------------------------------------------------------------------
def pred_rows(path):
    return [dict(video=r["video"], model=r["model"], seed=int(r["seed"]), pred=int(r["pred"]),
                 used=int(r["used"]), excluded=int(r["excluded"])) for r in read(path)]


def run_report(preds, out, plan=None, sealed=None, shooting=None):
    from abd import report as P
    meta = {v: P.parse(v) for v in sorted({p["video"] for p in preds})}
    done = None
    if plan is not None:
        done = P.check_complete(preds, plan, sealed, shooting)
    table = P.per_run(meta, preds)
    write(out / "EVAL_BY_MODEL_SEED.csv", table)
    write(out / "EVAL_SEED_SUMMARY.csv", P.seed_summary(table))
    write(out / "EVAL_SEATED_PRESS.csv", P.seated_direction(meta, preds))
    write(out / "EVAL_DISCORDANT.csv", P.discordant(meta, preds))
    write(out / "EVAL_PER_VIDEO.csv", P.per_video(meta, preds))
    write(out / "EVAL_CONFUSION_4x5.csv", P.confusion_long(meta, preds))
    write(out / "EVAL_CLASS_METRICS.csv", P.class_metrics(meta, preds))
    write(out / "EVAL_PAIR_TABLE.csv", P.pair_table(meta, preds))
    # official model recount by a separate plain implementation; must equal the table above
    rc = P.independent_recount(meta, preds, *OFFICIAL)
    t = {r["unit"]: r for r in table if (r["model"], r["seed"]) == OFFICIAL}["all"]
    require(rc["correct"] == t["correct"] and rc["n"] == t["n"] and rc["no_prediction"] == t["no_prediction"]
            and abs(rc["macro_f1"] - t["macro_f1"]) < 1e-12, "official recount differs from the report table")
    write(out / "EVAL_OFFICIAL_R_S42_RECOUNT.csv", [rc])
    print("report: %d videos, %d runs" % (len(meta), len({(p['model'], p['seed']) for p in preds})))
    return dict(meta=meta, table=table, complete=done, recount=rc)


def cmd_report(args):
    out = out_dir(args.out)
    with lock(out):
        plan = read(PLAN) if args.plan_check else None
        run_report(pred_rows(args.pred), out, plan)


NEAR_TIE = 1e-4   # F07-P2-01: below this top-2 margin a batch-composition difference could flip a label


def near_ties(vrows, wrows):
    out = []
    for level, rows in (("video", vrows), ("window", wrows)):
        for r in rows:
            if r["p0"] == "":
                continue
            p = sorted(float(r["p%d" % c]) for c in range(4))
            if p[-1] - p[-2] < NEAR_TIE:
                out.append(dict(level=level, video=r["video"], model=r["model"], seed=r["seed"],
                                start=r.get("start", ""), margin=p[-1] - p[-2]))
    return out


# --- official F07 run --------------------------------------------------------------------------
def cmd_official(args):
    """Approved sealed set only: gate -> all 30 hash-checked -> extract once -> 12 models -> 360 rows -> report."""
    out = fresh_dir(args.out)
    with lock(out):
        approval = sealed_gate()
        sealed, shooting, plan = _csv(SEALED_MANIFEST), _csv(SHOOTING), read(PLAN)
        from abd import report as P
        P.check_complete([dict(video=v, model=m, seed=s) for v in P.plan_rows(plan) for m in P.MODELS for s in P.SEEDS],
                         plan, sealed, shooting)          # inputs agree before anything is extracted
        items = sealed_videos()
        (out / "coords").mkdir()
        (out / "pred").mkdir()
        (out / "report").mkdir()
        record = dict(started=now(), approval=approval, code=codehash(), settings=V.SETTINGS, orientation="upright",
                      sealed_manifest_sha256=digest(SEALED_MANIFEST), shooting_manifest_sha256=digest(SHOOTING),
                      videos=[], status="running")
        (out / "official_run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
        shas = {}
        for stem, path, row in items:
            try:
                info = extract_one(stem, path, out / "coords", "upright", "strict", "sealed", row["sha256"])
            except Exception as e:      # stop; keep everything; no deletion, no rerun
                record.update(status="extraction_error", error="%s: %s" % (stem, e), finished=now())
                (out / "official_run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
                raise
            shas[stem] = row["sha256"]
            record["videos"].append(dict(video=stem, sha256=row["sha256"], npz_sha256=info["npz_sha256"]))
        write(out / "coords" / "extraction_log.csv",
              [{k: v for k, v in json.loads((out / "coords" / (s + ".json")).read_text()).items()
                if k != "nonfinite_world_tick_list"} for s in sorted(shas)])
        coords = {}
        for stem in sorted(shas):
            coords[stem], _ = coords_for(out / "coords", stem, shas[stem])
        require(sorted(p.stem for p in (out / "coords").glob("*.npz")) == sorted(shas), "coordinate set")
        vrows = run_inference(coords, out / "pred", shas)
        preds = [dict(video=r["video"], model=r["model"], seed=r["seed"], pred=r["pred"], used=r["used"],
                      excluded=r["excluded"]) for r in vrows]
        rep = run_report(preds, out / "report", plan, sealed, shooting)
        write_rows(out / "report" / "EVAL_NEAR_TIES.csv", near_ties(vrows, read(out / "pred" / "predictions_window.csv")),
                   ("level", "video", "model", "seed", "start", "margin"))
        record.update(status="complete", finished=now(), complete=rep["complete"],
                      pred_sha256={f.name: digest(f) for f in sorted((out / "pred").glob("*.csv"))},
                      official=rep["recount"])
        (out / "official_run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str))


# --- visualize -------------------------------------------------------------------------------
def cmd_visualize(args):
    from abd import visualize as Z
    out = out_dir(args.out)
    if args.set == "sealed":
        stem, path, row = select_sealed(args.video)
        require(args.pred, "sealed visualization needs --pred <official predictions_video.csv>")
        d, info = coords_for(args.coords, stem, row["sha256"])
    else:
        (stem, path, _), = resolve(argparse.Namespace(set=args.set, ids=[Path(args.video).stem], videos=[args.video]))
        d, info = coords_for(args.coords, stem, V.sha(path))
    require(args.orientation in (None, info["orientation"]),
            "orientation %s differs from extraction (%s)" % (args.orientation, info["orientation"]))
    with lock(out):
        res = Z.render(path, d, args.model, args.seed, out / ("%s_%s-S%d.mp4" % (stem, args.model, args.seed)),
                       out / ("%s_%s-S%d_ticks.csv" % (stem, args.model, args.seed)), info["orientation"])
    if args.pred:
        ref = [r for r in read(args.pred) if (r["video"], r["model"], r["seed"]) == (stem, args.model, str(args.seed))]
        require(len(ref) == 1, "official row missing for %s %s-S%d" % (stem, args.model, args.seed))
        ok = int(ref[0]["pred"]) == res["pred"] and (
            res["prob"] is None and ref[0]["p0"] == "" or
            res["prob"] is not None and all(float(ref[0]["p%d" % c]) == res["prob"][c] for c in range(4)))
        require(ok, "visualization prediction differs from the official result for %s" % stem)
    print(json.dumps(dict(video=stem, **{k: res[k] for k in ("frames", "pred", "windows", "used")}), ensure_ascii=False))
    return res


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m abd.evaluate")
    sub = a.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--set", choices=("dev", "probe", "sealed"), required=True)
    e.add_argument("--ids", nargs="*")
    e.add_argument("--videos", nargs="*")
    e.add_argument("--orientation", choices=V.ORIENTATIONS, default="strict")
    e.add_argument("--frame-count", choices=("strict", "warn"), default="strict")
    e.add_argument("--out", required=True)
    i = sub.add_parser("infer")
    i.add_argument("--coords", required=True)
    i.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--pred", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--plan-check", action="store_true", help="require the 30 planned videos x 12 models")
    o = sub.add_parser("official")
    o.add_argument("--out", required=True)
    z = sub.add_parser("visualize")
    z.add_argument("--set", choices=("dev", "probe", "sealed"), required=True)
    z.add_argument("--video", required=True)
    z.add_argument("--coords", required=True)
    z.add_argument("--pred", default=None, help="predictions_video.csv to compare with (required for sealed)")
    z.add_argument("--model", default="R")
    z.add_argument("--seed", type=int, default=42)
    z.add_argument("--orientation", choices=V.ORIENTATIONS, default=None,
                   help="optional; must equal the orientation recorded at extraction")
    z.add_argument("--out", required=True)
    args = a.parse_args(argv)
    return dict(extract=cmd_extract, infer=cmd_infer, report=cmd_report, official=cmd_official,
                visualize=cmd_visualize)[args.cmd](args)


if __name__ == "__main__":
    main()

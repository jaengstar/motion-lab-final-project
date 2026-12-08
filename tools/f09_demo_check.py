"""F09: check the rendered demo against the plan, the stored official prediction tables and the encoded file.

1. plan     every clip scene shows exactly the planned ticks, in order, each written twice
2. ledger   at every drawn tick the clip judgment, its largest mean softmax, the shown window (it must contain the
            tick and be the latest such window; no window is shown when none contains it), its four softmax values,
            its label and the right/wrong marks equal results/restricted/F07/official/pred
3. content  all four classes appear; the official model is wrong in at least one shown window of the failure scene
            while its clip judgment is right; the comparison scene is not marked official and its clip judgment is wrong
4. file     the MP4 is decoded from the first to the last frame; frame count, size, frame rate, duration, codec and
            track list are read from the file itself (macOS avmediainfo), not from what the writer was asked to do
Stills of the final file (decoded, not re-rendered) are saved next to it for viewing.

usage: python tools/f09_demo_check.py --demo results/restricted/F09/demo [--name DEMO]
writes results/F09/F09_DEMO_CHECK.json and <demo>/stills/*.png
"""
import argparse, csv, json, re, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results/restricted/F07/official/pred"
COORDS = ROOT / "results/restricted/F07/official/coords"
WINDOW, FPS = 30, 15
TRUE = {"SQ": 0, "CU": 1, "PS": 2, "PT": 2, "EX": 3}
NAMES = ["Squat", "Bicep Curl", "Shoulder Press", "Triceps Extension"]


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def spans(ticks):
    """Runs of consecutive ticks -> [(first, last)]."""
    out = []
    for t in ticks:
        if out and t == out[-1][1] + 1:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [tuple(x) for x in out]


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--name", default="DEMO")
    ap.add_argument("--plan", default=str(ROOT / "config/F09_DEMO_PLAN.json"))
    a = ap.parse_args()
    demo = Path(a.demo)
    plan = json.loads(Path(a.plan).read_text())
    rows = read(demo / (a.name + "_TICKS.csv"))
    scenes = json.loads((demo / (a.name + "_SCENES.json")).read_text())
    vid = {(r["video"], r["model"], r["seed"]): r for r in read(PRED / "predictions_video.csv")}
    win = {}
    for r in read(PRED / "predictions_window.csv"):
        win.setdefault((r["video"], r["model"], r["seed"]), {})[int(r["start"])] = r
    stems = {p.stem.split("_")[1]: p.stem for p in COORDS.glob("*.npz")}
    problems, per_scene, worst = [], [], 0.0
    clips = [s for s in plan["scenes"] if s["kind"] == "clip"]
    for sc in clips:
        mine = [r for r in rows if r["scene"] == sc["id"]]
        ticks = [int(r["tick"]) for r in mine]
        if ticks != list(range(sc["first_tick"], sc["last_tick"] + 1)):
            problems.append("%s: drawn ticks are not the planned ticks" % sc["id"])
        stem = stems[sc["shot"]]
        key = (stem, sc["model"], str(sc["seed"]))
        v, w = vid[key], win[key]
        true = TRUE[stem.split("_")[3]]
        order = sorted(w)
        bad = 0
        for r in mine:
            i = int(r["tick"])
            cover = [s for s in order if s <= i < s + WINDOW]
            want = cover[-1] if cover else None
            ok = int(r["true"]) == true and int(r["video_pred"]) == int(v["pred"]) and int(r["shown_video_right"]) == int(int(v["pred"]) == true)
            d = abs(float(r["video_max_prob"]) - float(v["max_prob"]))
            ok = ok and int(r["out_frame_last"]) - int(r["out_frame_first"]) == 1
            if want is None:
                ok = ok and r["window_start"] == "" and r["window_pred"] == ""
            else:
                p = [float(w[want]["p%d" % c]) for c in range(4)]
                ok = ok and r["window_start"] != "" and int(r["window_start"]) == want and int(r["window_pred"]) == p.index(max(p)) \
                    and int(r["shown_window_right"]) == int(p.index(max(p)) == true)
                if r["window_start"] != "":
                    d = max([d] + [abs(float(r["win_p%d" % c]) - p[c]) for c in range(4)])
            worst = max(worst, d)
            bad += (not ok) or d > 1e-9
        if bad:
            problems.append("%s: %d drawn ticks differ from the stored tables" % (sc["id"], bad))
        wrong_ticks = [int(r["tick"]) for r in mine if r["shown_window_right"] == "0"]
        none_ticks = [int(r["tick"]) for r in mine if r["window_start"] == ""]
        first_out = int(mine[0]["out_frame_first"])
        to_out = lambda t: round((first_out + 2 * (t - sc["first_tick"])) / scenes["fps"], 2)
        wp = [int(np.argmax([float(w[s]["p%d" % c]) for c in range(4)])) for s in order]
        per_scene.append(dict(
            scene=sc["id"], shot=sc["shot"], model="%s-S%s" % (sc["model"], sc["seed"]), group=sc["group"], true=NAMES[true],
            clip_judgment=NAMES[int(v["pred"])], clip_judgment_right=int(v["pred"]) == true, clip_max_mean_softmax=round(float(v["max_prob"]), 4),
            windows_of_clip=len(order), wrong_windows_of_clip=sum(x != true for x in wp),
            wrong_window_spans_s=[[s / FPS, (s + WINDOW) / FPS] for s, x in zip(order, wp) if x != true],
            source_part_s=[sc["first_tick"] / FPS, (sc["last_tick"] + 1) / FPS], ticks=len(mine), mismatches=bad,
            shown_wrong_source_s=[[a_ / FPS, (b_ + 1) / FPS] for a_, b_ in spans(wrong_ticks)],
            shown_wrong_demo_s=[[to_out(a_), to_out(b_ + 1)] for a_, b_ in spans(wrong_ticks)],
            no_window_source_s=[[a_ / FPS, (b_ + 1) / FPS] for a_, b_ in spans(none_ticks)],
            demo_s=[round(first_out / scenes["fps"], 2), round((int(mine[-1]["out_frame_last"]) + 1) / scenes["fps"], 2)]))
    classes = sorted({s["true"] for s in per_scene})
    if len(classes) != 4:
        problems.append("not all four classes are shown: %s" % classes)
    off = [s for s in per_scene if s["group"] == "failure_official"]
    cmp_ = [s for s in per_scene if s["group"] == "failure_comparison"]
    if not (off and off[0]["clip_judgment_right"] and off[0]["shown_wrong_demo_s"]):
        problems.append("official failure scene does not show a wrong window with a right clip judgment")
    if not (cmp_ and not cmp_[0]["clip_judgment_right"]):
        problems.append("comparison failure scene does not show a wrong clip judgment")
    if any(r["shown_as_official"] != ("1" if (r["model"], r["seed"]) == ("R", "42") else "0") for r in rows):
        problems.append("official / comparison marking")
    # --- the encoded file -----------------------------------------------------------------------
    mp4 = demo / (a.name + ".mp4")
    cap = cv2.VideoCapture(str(mp4))
    stills = demo / "stills"
    stills.mkdir(exist_ok=True)
    want = {}
    for s in scenes["scenes"]:
        mid = (s["out_frame_first"] + s["out_frame_last"]) // 2
        want[mid] = "%s_mid" % s["id"]
    for s in per_scene:
        for k, (x, y) in enumerate(s["shown_wrong_demo_s"]):
            want[int(round((x + y) / 2 * scenes["fps"]))] = "%s_wrong%d" % (s["scene"], k + 1)
    n, size, mean_levels = 0, None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        size = [f.shape[1], f.shape[0]]
        if n in want:
            cv2.imwrite(str(stills / ("%04d_%s.png" % (n, want[n]))), f)
        if n % 30 == 0:
            mean_levels.append(float(f.mean()))
        n += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    info = subprocess.run(["avmediainfo", str(mp4)], capture_output=True, text=True).stdout
    fmt = re.findall(r"Format: (.+)", info)
    tracks = re.findall(r"Track \d+: (\w+)", info)
    dur = re.search(r"Duration: ([\d.]+) seconds", info)
    dims = re.search(r"Presentation Dimensions: (\d+) x (\d+)", info)
    file = dict(name=mp4.name, bytes=mp4.stat().st_size, decoded_frames=n, planned_frames=scenes["frames"], decoded_size=size,
                reader_fps=fps, container_duration_s=float(dur.group(1)) if dur else None, formats=fmt, tracks=tracks,
                presentation_size=[int(dims.group(1)), int(dims.group(2))] if dims else None,
                black_or_blank_samples=sum(m < 5 for m in mean_levels))
    if n != scenes["frames"]:
        problems.append("decoded %d frames, planned %d" % (n, scenes["frames"]))
    if size != [1920, 1080] or not fmt or "H.264" not in fmt[0] or tracks != ["Video"]:
        problems.append("file format: %s %s %s" % (size, fmt, tracks))
    if not (60 <= n / scenes["fps"] <= 180):
        problems.append("length outside 60-180 s")
    rec = dict(what="F09 demo compared with its plan, the stored official prediction tables and the encoded file",
               problems=problems, ticks=len(rows), largest_abs_difference=worst, seconds=n / scenes["fps"], classes_shown=classes,
               file=file, scenes=per_scene, cards=[dict(id=s["id"], demo_s=[round(s["out_start_s"], 2), round(s["out_end_s"], 2)])
                                                   for s in scenes["scenes"] if s["kind"] == "card"])
    out = ROOT / "results/F09/F09_DEMO_CHECK.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(dict(problems=problems, ticks=len(rows), seconds=rec["seconds"], file=file), ensure_ascii=False))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

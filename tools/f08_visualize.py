"""F08 visualiser (separate from the frozen abd/visualize.py, which is not changed).

Draws one recorded clip with the STORED predictions of one model: no model is loaded and nothing is predicted
again. Every number on the screen is read from a prediction table that already exists.

Added to the frozen display: the true label, right/wrong marks for the clip judgment and for the current window,
the largest mean softmax, a colour legend for the window timeline with wrong windows marked, a legend for the
joint dots, left/right visibility, and notes that this is an offline analysis and that softmax is a model output,
not the chance of being right. Joint angles and wrist height stay an aid; they are not the input of model R.

kinds
  sealed    one of the 30 sealed clips, official ledger           --video T13
  external  a labelled part of an external source file           --video NAME --coords DIR --pred DIR --source FILE --true K
  dev       a development video with its OOF predictions          --video ID --coords DIR
options: --model R --seed 42 --out DIR [--skeleton-only] [--from S --to S]
Writes NAME_MODEL-Sseed.mp4 and NAME_MODEL-Sseed_ticks.csv (what was drawn at every tick, for checking).
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abd.features import geometry, NAMES      # noqa: E402
from abd import video as V                     # noqa: E402

LABELS = ["Squat", "Bicep Curl", "Shoulder Press", "Triceps Ext."]
COLORS = [(66, 135, 245), (52, 168, 83), (234, 140, 0), (171, 71, 188)]
GOOD, BAD, GREY, WHITE, BLUE = (90, 200, 120), (235, 90, 90), (170, 170, 170), (235, 235, 235), (160, 200, 255)
PANEL, H = 560, 720
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
EDGES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
         (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32), (15, 17), (15, 19),
         (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20), (0, 1), (1, 2), (2, 3), (3, 7), (0, 4),
         (4, 5), (5, 6), (6, 8), (9, 10))
LEFT, RIGHT = (11, 13, 15, 23, 25, 27), (12, 14, 16, 24, 26, 28)
TRUE = {"SQ": 0, "CU": 1, "PS": 2, "PT": 2, "EX": 3}


def font(size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def ledger(pred_dir, stem, model, seed):
    """Stored judgment of one clip by one model: (video row, {window start: probabilities or None})."""
    v = [r for r in read(Path(pred_dir) / "predictions_video.csv") if (r["video"], r["model"], r["seed"]) == (stem, model, str(seed))]
    assert len(v) == 1, "stored judgment missing or repeated: %s %s-S%s" % (stem, model, seed)
    w = {int(r["start"]): (None if r["reason"] else [float(r["p%d" % c]) for c in range(4)])
         for r in read(Path(pred_dir) / "predictions_window.csv") if (r["video"], r["model"], r["seed"]) == (stem, model, str(seed))}
    v = v[0]
    return dict(pred=int(v["pred"]), prob=None if v["p0"] == "" else [float(v["p%d" % c]) for c in range(4)],
                used=int(v["used"]), total=int(v["total"]), excluded=int(v["excluded"])), w


def oof_ledger(vid, model, seed):
    led = {r["id"]: r for r in read(ROOT / "data/development.csv")}
    fold = next(k for k in "1234" if led[vid]["g" + k] == "oof")
    run = ROOT / "runs" / ("%s-F%s-S%d" % (model, fold, seed))
    with np.load(run / "windows.npz") as z:
        w = {int(a.split("@")[1]): [float(x) for x in p] for a, p in zip(z["wid"], z["prob"]) if a.split("@")[0] == vid}
    r = next(r for r in json.loads((run / "oof.json").read_text())["rows"] if r["id"] == vid)
    return dict(pred=int(r["pred"]), prob=[float(x) for x in r["prob"]], used=int(r["used"]), total=int(r["used"]) + int(r["excluded"]),
                excluded=int(r["excluded"])), w, int(led[vid]["y"]), fold


def render(ticks, d, judged, wins, true, title, note, mp4, tick_csv, skeleton_only=False, t_from=None, t_to=None):
    """ticks: iterable of (tick, seconds, BGR). judged/wins: stored values. Returns what was drawn."""
    import cv2
    from PIL import Image, ImageDraw
    g, ok = geometry(d["raw"]) if len(d["ids"]) else (np.zeros((0, 10)), np.zeros(0, bool))
    row = {int(t): k for k, t in enumerate(d["ids"])}
    order = sorted(wins)
    first, last = int(d["sampled"][0]), int(d["sampled"][-1])
    span = max(1, last - first + 1)
    f_big, f, f_s, f_xs = font(27), font(20), font(16), font(14)
    writer, rows = None, []
    q = list(LEFT + RIGHT)
    mark = lambda c: ("정답", GOOD) if c == true else ("오답", BAD)
    for i, t, bgr in ticks:
        if (t_from is not None and t < t_from) or (t_to is not None and t > t_to):
            continue
        h0, w0 = bgr.shape[:2]
        scale = H / h0
        frame = cv2.resize(bgr, (int(round(w0 * scale)), H), interpolation=cv2.INTER_AREA)
        if skeleton_only:
            frame[:] = (40, 36, 34)
        k = row.get(int(i))
        if k is not None:
            xy = d["img"][k] * [frame.shape[1], frame.shape[0]]
            good = np.isfinite(xy).all(1)
            pts = np.where(good[:, None], xy, 0).astype(int)
            for a, b in EDGES:
                if good[a] and good[b] and (not skeleton_only or (a >= 11 and b >= 11)):
                    cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 3, cv2.LINE_AA)
            for j in range(11, 33):
                if good[j]:
                    v = d["vis"][k, j]
                    c = int(255 * min(1.0, max(0.0, float(v)))) if np.isfinite(v) else 128
                    cv2.circle(frame, tuple(pts[j]), 5, (0, c, 255 - c) if np.isfinite(v) else (160, 160, 160), -1, cv2.LINE_AA)
        cover = [s for s in order if s <= i < s + V.WINDOW]
        cur = cover[-1] if cover else None
        p = wins[cur] if cur is not None else None
        canvas = Image.new("RGB", (frame.shape[1] + PANEL, H), (24, 24, 28))
        canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (0, 0))
        dr = ImageDraw.Draw(canvas)
        x0, y = frame.shape[1] + 18, 12
        dr.text((x0, y), title, font=f_s, fill=WHITE); y += 22
        dr.text((x0, y), "녹화된 영상을 나중에 분석한 화면 (실시간 아님)", font=f_xs, fill=GREY); y += 24
        dr.text((x0, y), "정답: %s" % LABELS[true], font=f_big, fill=WHITE); y += 38
        if judged["pred"] >= 0:
            m, col = mark(judged["pred"])
            dr.text((x0, y), "영상 전체 판정: %s" % LABELS[judged["pred"]], font=f, fill=COLORS[judged["pred"]])
            dr.text((x0 + 400, y), m, font=f, fill=col); y += 26
            dr.text((x0, y), "창 %d개의 평균 softmax 중 최댓값 %.2f" % (judged["used"], max(judged["prob"])), font=f_xs, fill=GREY); y += 26
        else:
            dr.text((x0, y), "영상 전체 판정: 예측 없음", font=f, fill=BAD); y += 52
        dr.text((x0, y), "t = %.2f s" % t, font=f_xs, fill=GREY); y += 20
        if p is not None:
            c = int(np.argmax(p))
            m, col = mark(c)
            dr.text((x0, y), "지금 창 %.0f–%.0f초: %s" % (cur / V.FPS, (cur + V.WINDOW) / V.FPS, LABELS[c]), font=f, fill=COLORS[c])
            dr.text((x0 + 400, y), m, font=f, fill=col); y += 28
            for c in range(4):
                dr.rectangle([x0 + 150, y + 3, x0 + 150 + int(300 * float(p[c])), y + 17], fill=COLORS[c])
                dr.text((x0, y), "%s %.2f" % (LABELS[c], p[c]), font=f_xs, fill=WHITE); y += 22
        else:
            dr.text((x0, y), "이 시점을 덮는 창 없음" if cur is None else "창 제외 (입력 무효)", font=f, fill=(220, 160, 80)); y += 116
        dr.text((x0, y), "softmax는 모델의 출력값이다. 정답일 확률이 아니다", font=f_xs, fill=GREY); y += 26
        dr.text((x0, y), "관절각 · 손목 높이 (보조 표시, 모델 R의 입력 아님)", font=f_s, fill=BLUE); y += 24
        if k is not None and ok[k]:
            a = g[k]
            dr.text((x0, y), "팔꿈치 L %3.0f° R %3.0f°   어깨 L %3.0f° R %3.0f°" % tuple(180 * a[[0, 1, 2, 3]]), font=f_xs, fill=WHITE); y += 20
            dr.text((x0, y), "고관절 L %3.0f° R %3.0f°   무릎 L %3.0f° R %3.0f°" % tuple(180 * a[[4, 5, 6, 7]]), font=f_xs, fill=WHITE); y += 20
            dr.text((x0, y), "손목 높이 L %.2f R %.2f  (0 골반, 1 어깨)" % (a[8], a[9]), font=f_xs, fill=WHITE); y += 26
        else:
            dr.text((x0, y), "사람을 찾지 못함" if k is None else "계산할 수 없는 프레임", font=f_xs, fill=BAD); y += 66
        dr.text((x0, y), "입력 품질", font=f_s, fill=BLUE); y += 24
        vl = vr = inside = None
        if k is not None:
            vl, vr = float(np.nanmean(d["vis"][k, list(LEFT)])), float(np.nanmean(d["vis"][k, list(RIGHT)]))
            iq = d["img"][k, q]
            fi = np.isfinite(iq).all(-1)
            inside = float(((iq >= 0) & (iq <= 1)).all(-1)[fi].mean()) if fi.any() else None
        dr.text((x0, y), "사람 검출 %s   가시성 왼쪽 %s 오른쪽 %s   화면 안 %s" % (
            "예" if k is not None else "아니오", "-" if vl is None else "%.2f" % vl, "-" if vr is None else "%.2f" % vr,
            "-" if inside is None else "%.2f" % inside), font=f_xs, fill=WHITE); y += 20
        dr.text((x0, y), "쓰인 창 %d / 전체 %d (제외 %d)   관절 점: 초록 = 가시성 높음, 빨강 = 낮음" % (
            judged["used"], judged["total"], judged["excluded"]), font=f_xs, fill=GREY); y += 20
        # timeline with legend; wrong windows get a red line under them
        ty = H - 92
        x1, x2 = x0, canvas.width - 18
        dr.text((x1, ty - 22), "2초 창마다의 예측 (아래 빨간 줄 = 틀린 창)", font=f_xs, fill=WHITE)
        for s in order:
            pw = wins[s]
            a_ = x1 + (x2 - x1) * (s - first) / span
            b_ = x1 + (x2 - x1) * (s + V.WINDOW - first) / span
            lane = ((s - first) // V.STRIDE) % 2
            c = int(np.argmax(pw)) if pw is not None else None
            dr.rectangle([a_, ty + 2 + 14 * lane, b_ - 1, ty + 13 + 14 * lane], fill=COLORS[c] if c is not None else (90, 90, 90))
            if c is not None and c != true:
                dr.rectangle([a_, ty + 34, b_ - 1, ty + 38], fill=BAD)
        cx = x1 + (x2 - x1) * (i - first) / span
        dr.line([cx, ty - 2, cx, ty + 42], fill=(255, 255, 255), width=2)
        lx = x1
        for c in range(4):
            dr.rectangle([lx, ty + 50, lx + 12, ty + 62], fill=COLORS[c])
            dr.text((lx + 16, ty + 47), LABELS[c], font=f_xs, fill=WHITE)
            lx += 34 + int(dr.textlength(LABELS[c], font=f_xs))
        dr.text((x1, ty + 68), note, font=f_xs, fill=GREY)
        img = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        if writer is None:
            writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), V.FPS, (img.shape[1], img.shape[0]))
            assert writer.isOpened(), "cannot open video writer"
        writer.write(img)
        rec = dict(tick=int(i), t=round(float(t), 6), detected=int(k is not None), true=true, video_pred=judged["pred"],
                   video_max_prob="" if judged["prob"] is None else max(judged["prob"]),
                   window_start="" if cur is None else cur, window_pred="" if p is None else int(np.argmax(p)),
                   **{"win_p%d" % c: ("" if p is None else float(p[c])) for c in range(4)},
                   vis_left="" if vl is None else vl, vis_right="" if vr is None else vr)
        for c, n in enumerate(NAMES):
            rec[n] = float(g[k, c]) if k is not None and ok[k] else ""
        rows.append(rec)
    if writer is not None:
        writer.release()
    with open(tick_csv, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return dict(frames=len(rows))


def part_ticks(source, first, last):
    """15 Hz ticks of frames first..last of a source file, time from the part's first frame (as tools/f08_external.py)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from f08_external import source_frames

    def frames():
        origin = None
        for n, pts, bgr in source_frames(source, stop_after=last):
            if n < first:
                continue
            origin = pts if origin is None else origin
            yield pts - origin, bgr
            if n == last:
                return
    return V.sample(frames())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=("sealed", "external", "dev"))
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", default="R")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--coords")
    ap.add_argument("--pred")
    ap.add_argument("--source")
    ap.add_argument("--true", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skeleton-only", action="store_true")
    ap.add_argument("--from", dest="t_from", type=float)
    ap.add_argument("--to", dest="t_to", type=float)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "%s-S%d" % (a.model, a.seed)
    if a.kind == "sealed":
        coords = Path(a.coords or ROOT / "results/restricted/F07/official/coords")
        stem = next(p.stem for p in sorted(coords.glob("*.npz")) if p.stem.split("_")[1] == a.video or p.stem == a.video)
        info = json.loads((coords / (stem + ".json")).read_text())
        judged, wins = ledger(a.pred or ROOT / "results/restricted/F07/official/pred", stem, a.model, a.seed)
        true = TRUE[stem.split("_")[3]]
        ticks = V.decode_ticks(ROOT / "sealed_test/videos" / info["file"], info["orientation"], "warn")
        title, note, name = "모델 %s · 직접 촬영 %s" % (tag, stem.split("_")[1]), "저장된 공식 평가 결과를 그린 것이다 (다시 예측하지 않음)", stem
    elif a.kind == "external":
        coords = Path(a.coords)
        info = json.loads((coords / (a.video + ".json")).read_text())
        judged, wins = ledger(a.pred, a.video, a.model, a.seed)
        true = a.true
        ticks = part_ticks(a.source, info["part"]["first_frame"], info["part"]["last_frame"])
        title, note, name = "모델 %s · 외부 자료 %s" % (tag, a.video), "저장된 외부 평가 결과를 그린 것이다 (다시 예측하지 않음)", a.video
    else:
        judged, wins, true, fold = oof_ledger(a.video, a.model, a.seed)
        coords = Path(a.coords)
        from abd import evaluate as E
        ticks = V.decode_ticks(E.DEV_VIDEOS / (a.video + ".mp4"), "strict", "warn")
        title, note, name = "모델 %s · 개발 자료 (OOF, fold %s)" % (tag, fold), "OOF: 이 영상의 그룹을 학습하지 않은 모델의 저장된 예측", a.video
    with np.load(coords / (name + ".npz")) as z:
        d = {k: z[k] for k in z.files}
    assert sorted(wins) == [int(s) for s in d["starts"]], "stored windows do not match the coordinate file"
    suffix = ("_skeleton" if a.skeleton_only else "") + ("" if a.t_from is None and a.t_to is None else "_%s-%ss" % (a.t_from or 0, a.t_to or "end"))
    res = render(ticks, d, judged, wins, true, title, note, out / ("%s_%s%s.mp4" % (name, tag, suffix)),
                 out / ("%s_%s%s_ticks.csv" % (name, tag, suffix)), a.skeleton_only, a.t_from, a.t_to)
    print(json.dumps(dict(video=name, model=tag, **res, pred=judged["pred"], true=true)))


if __name__ == "__main__":
    main()

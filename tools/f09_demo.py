"""F09 demo renderer (separate from the frozen abd/visualize.py and from tools/f08_visualize.py; neither is changed).

Draws the scenes of config/F09_DEMO_PLAN.json into one 1920x1080 H.264 MP4. Nothing is extracted or predicted
again: every clip is drawn from the STORED official coordinates and the STORED official prediction tables
(results/restricted/F07/official). The sealed source files are only decoded for the picture.

On the screen: the true exercise, the whole-clip judgment, the judgment of the 2 s window that covers the current
time (none is shown when no window covers it), right/wrong marks, model and seed, the softmax values of the
current window, a timeline of all windows with a legend, and a note that this is an offline analysis.
Softmax is called a model output, never the chance of being right.

Privacy: on the displayed picture only, the face is replaced by a mosaic and everything away from the body is
blurred. The source files and the model input (stored coordinates) are not touched.

usage: python tools/f09_demo.py --out results/restricted/F09/demo [--plan config/F09_DEMO_PLAN.json] [--diagnostics]
writes DEMO.mp4, DEMO_TICKS.csv (what was drawn at every analysis tick) and DEMO_SCENES.json (frame ranges)
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from abd import video as V                      # noqa: E402
from abd.base import require                    # noqa: E402
from abd.features import geometry               # noqa: E402
import f08_visualize as F8                      # noqa: E402  (ledger reader, skeleton edges; read only)

W, H, OUT_FPS, REPEAT = 1920, 1080, 30, 2       # each 15 Hz tick is written twice
VX, VW = 24, 608                                # video column
PX, PR = 688, 1884                              # panel left and right edge
BG, WHITE, GREY, DIM = (18, 18, 22), (240, 240, 240), (170, 170, 176), (110, 110, 118)
GOOD, BAD, AMBER = (70, 190, 110), (232, 84, 84), (240, 176, 64)
NAMES = ["Squat", "Bicep Curl", "Shoulder Press", "Triceps Extension"]
COLORS = F8.COLORS
BODY = [e for e in F8.EDGES if e[0] >= 11 and e[1] >= 11]
TRUE = F8.TRUE
COORDS = ROOT / "results/restricted/F07/official/coords"
PRED = ROOT / "results/restricted/F07/official/pred"
EPOCHS = json.loads((ROOT / "config/F06_FINAL_EPOCHS.json").read_text())
OFFICIAL = (EPOCHS["official"]["model"], int(EPOCHS["official"]["seed"]))
# what the geometry values are for each model (shown only with --diagnostics)
INPUT_NOTE = {"K1": "관절각·손목 높이: 보조 분석값 (이 모델의 입력 아님)", "R": "관절각·손목 높이: 보조 분석값 (이 모델의 입력 아님)",
              "G": "관절각·손목 높이: 이 모델의 실제 입력", "H": "관절각·손목 높이: 좌표와 함께 이 모델의 입력"}
_FONTS = {}


def font(size, bold=False):
    from PIL import ImageFont
    key = (size, bold)
    if key not in _FONTS:
        try:
            _FONTS[key] = ImageFont.truetype(F8.FONT, size, index=6 if bold else 0)
        except (OSError, ValueError):
            _FONTS[key] = ImageFont.truetype(F8.FONT, size)
    return _FONTS[key]


def badge(dr, x, y, ok, size=34):
    f = font(size, True)
    t = "정답" if ok else "오답"
    w = int(dr.textlength(t, font=f))
    dr.rounded_rectangle([x, y, x + w + 36, y + size + 20], radius=12, fill=GOOD if ok else BAD)
    dr.text((x + 18, y + 7), t, font=f, fill=(16, 16, 18))
    return w + 36


def protect(cv2, frame, pts, good, T):
    """Displayed picture only: blur away from the body, mosaic on the face."""
    blur = cv2.GaussianBlur(frame, (0, 0), 24)
    if pts is None:
        return blur
    mask = np.zeros(frame.shape[:2], np.uint8)
    if all(good[j] for j in (11, 12, 23, 24)):
        cv2.fillConvexPoly(mask, np.array([pts[j] for j in (11, 12, 24, 23)], np.int32), 255)
    for a, b in BODY:
        if good[a] and good[b]:
            cv2.line(mask, tuple(pts[a]), tuple(pts[b]), 255, max(8, int((0.54 if a >= 23 else 0.48) * T)))
    for j in (15, 16):                      # hands and what they hold
        if good[j]:
            cv2.circle(mask, tuple(pts[j]), int(0.42 * T), 255, -1)
    head = [j for j in range(11) if good[j]]
    if head:
        c = pts[head].mean(0).astype(int)
        cv2.circle(mask, tuple(c), int(0.46 * T), 255, -1)
    alpha = cv2.GaussianBlur(mask, (0, 0), max(2.0, 0.07 * T))[..., None].astype(np.float32) / 255
    out = (frame * alpha + blur * (1 - alpha)).astype(np.uint8)
    if head:
        rx, ry = int(0.33 * T), int(0.40 * T)
        x1, y1 = max(0, c[0] - rx), max(0, c[1] - ry)
        x2, y2 = min(out.shape[1], c[0] + rx), min(out.shape[0], c[1] + ry)
        if x2 > x1 and y2 > y1:
            roi = out[y1:y2, x1:x2]
            b = max(10, int(0.17 * T))
            small = cv2.resize(roi, (max(1, roi.shape[1] // b), max(1, roi.shape[0] // b)), interpolation=cv2.INTER_AREA)
            mosaic = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
            ell = np.zeros(roi.shape[:2], np.uint8)
            cv2.ellipse(ell, (c[0] - x1, c[1] - y1), (rx, ry), 0, 0, 360, 255, -1)
            roi[ell > 0] = mosaic[ell > 0]
    return out


def card(lines, chips=False):
    """A text frame. lines: (text, size, colour, bold)."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    total = sum(s + 34 for _, s, _, _ in lines) + (110 if chips else 0)
    y = (H - total) // 2
    for k, (t, s, col, bold) in enumerate(lines):
        f = font(s, bold)
        dr.text(((W - dr.textlength(t, font=f)) / 2, y), t, font=f, fill=col)
        y += s + 34
        if chips and k == 1:
            f2 = font(40, True)
            widths = [int(dr.textlength(n, font=f2)) + 56 for n in NAMES]
            x = (W - sum(widths) - 3 * 28) // 2
            for n, wd, col2 in zip(NAMES, widths, COLORS):
                dr.rounded_rectangle([x, y + 10, x + wd, y + 80], radius=16, fill=col2)
                dr.text((x + 28, y + 22), n, font=f2, fill=(16, 16, 18))
                x += wd + 28
            y += 110
    return np.asarray(im)[:, :, ::-1].copy()


def clip_frames(scene, index, n_scenes, diagnostics):
    """Yield (BGR 1920x1080, record) for every analysis tick of the scene's part."""
    import cv2
    from PIL import Image, ImageDraw
    stem = next(p.stem for p in sorted(COORDS.glob("*.npz")) if p.stem.split("_")[1] == scene["shot"])
    info = json.loads((COORDS / (stem + ".json")).read_text())
    model, seed = scene["model"], int(scene["seed"])
    judged, wins = F8.ledger(PRED, stem, model, seed)
    with np.load(COORDS / (stem + ".npz")) as z:
        d = {k: z[k] for k in z.files}
    assert sorted(wins) == [int(s) for s in d["starts"]], "stored windows do not match the coordinate file"
    true = TRUE[stem.split("_")[3]]
    order = sorted(wins)
    wpred = {s: (None if wins[s] is None else int(np.argmax(wins[s]))) for s in order}
    n_used = sum(p is not None for p in wpred.values())
    n_wrong = sum(p is not None and p != true for p in wpred.values())
    row = {int(t): k for k, t in enumerate(d["ids"])}
    g, gok = geometry(d["raw"])
    first, last = int(d["sampled"][0]), int(d["sampled"][-1])
    span = max(1, last - first + 1)
    official = (model, seed) == OFFICIAL
    ep = EPOCHS["epochs"][model][str(seed)]
    # one body scale per clip, in pixels of the displayed picture: 90th percentile of the torso length
    hh = H
    torso = np.linalg.norm(((d["img"][:, 11] + d["img"][:, 12]) / 2 - (d["img"][:, 23] + d["img"][:, 24]) / 2) * [VW, hh], axis=1)
    T = float(np.nanpercentile(torso, 90))
    head = "%s 모델 %s (시드 %d)" % ("공식" if official else "비교", model, seed)
    if scene["group"] == "normal":
        tag = "장면 %d / %d · 정상 사례" % (index, n_scenes)
        cap = ["영상 전체 판정과 2초 창 %d개가 모두 정답입니다" % n_used] if n_wrong == 0 and judged["pred"] == true else \
              ["2초 창 %d개 중 %d개가 오답입니다" % (n_used, n_wrong)]
    elif official:
        tag = "장면 %d / %d · 실패 사례 (공식 모델)" % (index, n_scenes)
        cap = ["영상 전체 판정은 %s입니다." % ("정답" if judged["pred"] == true else "오답"),
               "2초 창 %d개 중 %d개가 오답입니다 (타임라인의 빨간 줄)." % (n_used, n_wrong)]
    else:
        tag = "장면 %d / %d · 실패 사례 (비교 모델)" % (index, n_scenes)
        o_ep = EPOCHS["epochs"][OFFICIAL[0]][str(OFFICIAL[1])]
        cap = ["공식 모델이 아닙니다. 학습 시드와 학습 Epoch 수가 다릅니다 (시드 %d·%d Epoch / 공식: 시드 %d·%d Epoch)." % (seed, ep, OFFICIAL[1], o_ep),
               "영상 전체 판정이 %s입니다. 2초 창 %d개 중 %d개가 오답입니다." % ("오답" if judged["pred"] != true else "정답", n_used, n_wrong)]
    f_tag, f_head, f_lab, f_cls, f_sub, f_bar, f_cap, f_small = font(30), font(44, True), font(28), font(62, True), font(26), font(28), font(27), font(22)
    for i, t, bgr in V.decode_ticks(ROOT / "sealed_test/videos" / info["file"], info["orientation"], "warn"):
        if i < scene["first_tick"]:
            continue
        if i > scene["last_tick"]:
            break
        h0, w0 = bgr.shape[:2]
        assert abs(w0 / h0 - VW / hh) < 0.01, "source aspect ratio is not the one the layout was made for"
        frame = cv2.resize(bgr, (VW, hh), interpolation=cv2.INTER_AREA)
        k = row.get(int(i))
        pts = good = None
        if k is not None:
            xy = d["img"][k] * [VW, hh]
            good = np.isfinite(xy).all(1)
            pts = np.where(good[:, None], xy, 0).astype(int)
        frame = protect(cv2, frame, pts, good, T)
        if k is not None:
            for a, b in BODY:
                if good[a] and good[b]:
                    cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 4, cv2.LINE_AA)
            for j in range(11, 33):
                if good[j]:
                    cv2.circle(frame, tuple(pts[j]), 7, (90, 230, 120), -1, cv2.LINE_AA)
        frame[:104] = (frame[:104] * 0.28).astype(np.uint8)
        frame[hh - 48:] = (frame[hh - 48:] * 0.28).astype(np.uint8)
        cover = [s for s in order if s <= i < s + V.WINDOW]     # windows that contain this tick
        cur = cover[-1] if cover else None                       # none: nothing is shown as the current window
        p = wins[cur] if cur is not None else None
        c = int(np.argmax(p)) if p is not None else None
        canvas = Image.new("RGB", (W, H), BG)
        canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (VX, 0))
        dr = ImageDraw.Draw(canvas)
        # label on the video
        dr.text((VX + 18, 8), "현재 2초 창 예측", font=f_small, fill=GREY)
        if c is not None:
            dr.text((VX + 18, 40), NAMES[c], font=font(46, True), fill=COLORS[c])
            badge(dr, VX + VW - 130, 30, c == true, 30)
        else:
            dr.text((VX + 18, 44), "해당 창 없음" if cur is None else "창 제외 (입력 무효)", font=font(36, True), fill=AMBER)
        dr.text((VX + 18, hh - 40), "원본 영상의 %.1f초" % t, font=f_small, fill=WHITE)
        # panel
        y = 30
        dr.text((PX, y), tag, font=f_tag, fill=GREY); y += 44
        dr.text((PX, y), head + ("" if official else "  — 공식 모델 아님"), font=f_head, fill=WHITE if official else AMBER); y += 70
        dr.line([PX, y, PR, y], fill=DIM, width=2); y += 20
        dr.text((PX, y), "실제 운동", font=f_lab, fill=GREY); y += 36
        dr.text((PX, y), NAMES[true], font=f_cls, fill=COLORS[true]); y += 92
        dr.text((PX, y), "영상 전체 예측 (2초 창 %d개의 평균)" % judged["used"], font=f_lab, fill=GREY); y += 36
        if judged["pred"] >= 0:
            dr.text((PX, y), NAMES[judged["pred"]], font=f_cls, fill=COLORS[judged["pred"]])
            badge(dr, PR - 150, y + 8, judged["pred"] == true)
            dr.text((PX, y + 74), "평균 Softmax 최댓값 %.2f" % max(judged["prob"]), font=f_sub, fill=GREY)
        else:
            dr.text((PX, y), "예측 없음", font=f_cls, fill=BAD)
        y += 124
        if cur is not None:
            dr.text((PX, y), "현재 2초 창 예측 (원본 영상의 %.0f~%.0f초 구간)" % (cur / V.FPS, (cur + V.WINDOW) / V.FPS), font=f_lab, fill=GREY)
        else:
            dr.text((PX, y), "현재 2초 창 예측", font=f_lab, fill=GREY)
        y += 36
        if c is not None:
            dr.text((PX, y), NAMES[c], font=f_cls, fill=COLORS[c])
            badge(dr, PR - 150, y + 8, c == true)
        else:
            dr.text((PX, y), "지금 시각을 포함하는 창이 없습니다" if cur is None else "창 제외 (입력 무효)", font=font(44, True), fill=AMBER)
        y += 92
        for q in range(4):
            v = None if p is None else float(p[q])
            top = p is not None and q == c
            dr.text((PX, y), NAMES[q], font=font(28, top), fill=WHITE if top else GREY)
            dr.rectangle([PX + 300, y + 6, PX + 300 + 700, y + 30], fill=(40, 40, 46))
            if v is not None:
                dr.rectangle([PX + 300, y + 6, PX + 300 + int(700 * v), y + 30], fill=COLORS[q])
                dr.text((PX + 1020, y), "%.2f" % v, font=font(28, top), fill=WHITE if top else GREY)
            y += 42
        dr.text((PX, y + 2), "막대: 현재 창의 Softmax 점수 (모델의 출력값이며, 정답일 확률이 아닙니다)", font=f_small, fill=DIM); y += 40
        if diagnostics:
            a = g[k] if k is not None and gok[k] else None
            dr.text((PX, y), INPUT_NOTE[model] + ("" if a is None else "  ·  팔꿈치 L %.0f° R %.0f°  손목 높이 L %.2f R %.2f" % (
                180 * a[0], 180 * a[1], a[8], a[9])), font=f_small, fill=(150, 190, 240))
        y = 786
        for line in cap:
            require(dr.textlength(line, font=f_cap) <= PR - PX, "caption wider than the panel: %s" % line)
            dr.text((PX, y), line, font=f_cap, fill=WHITE if scene["group"] == "normal" else AMBER); y += 38
        # timeline of all windows of the clip; the shown part is framed
        ty = 912
        dr.text((PX, ty - 40), "2초 창별 예측 (영상 전체 · 창이 1초씩 겹쳐 두 줄 · 빨간 줄 = 오답 창 · 흰 선 = 현재 시각)", font=f_small, fill=GREY)
        X = lambda tick: PX + (PR - PX) * (tick - first) / span
        for s in order:
            lane = ((s - first) // V.STRIDE) % 2
            q = wpred[s]
            dr.rectangle([X(s), ty + 22 * lane, X(s + V.WINDOW) - 2, ty + 18 + 22 * lane], fill=COLORS[q] if q is not None else (90, 90, 90))
            if q is not None and q != true:
                dr.rectangle([X(s), ty + 48, X(s + V.WINDOW) - 2, ty + 56], fill=BAD)
        dr.rectangle([X(scene["first_tick"]) - 3, ty - 6, X(scene["last_tick"] + 1) + 3, ty + 62], outline=WHITE, width=2)
        dr.line([X(i), ty - 10, X(i), ty + 66], fill=WHITE, width=3)
        lx = PX
        for q in range(4):
            dr.rectangle([lx, ty + 78, lx + 18, ty + 96], fill=COLORS[q])
            dr.text((lx + 26, ty + 73), NAMES[q], font=f_small, fill=WHITE)
            lx += 60 + int(dr.textlength(NAMES[q], font=f_small))
        dr.text((lx + 10, ty + 73), "흰 테두리 = 이 장면에서 보여 주는 구간", font=f_small, fill=GREY)
        dr.text((PX, H - 56), "녹화된 영상을 나중에 분석한 화면입니다 (실시간 아님) · 저장된 공식 평가 결과를 그렸습니다 · 얼굴과 배경은 화면에서만 가렸습니다",
                font=f_small, fill=DIM)
        rec = dict(scene=scene["id"], shot=scene["shot"], model=model, seed=seed, tick=int(i), t=round(float(t), 6),
                   detected=int(k is not None), true=true, video_pred=judged["pred"],
                   video_max_prob="" if judged["prob"] is None else max(judged["prob"]),
                   window_start="" if cur is None else cur, window_pred="" if c is None else c,
                   **{"win_p%d" % q: ("" if p is None else float(p[q])) for q in range(4)},
                   shown_window_right="" if c is None else int(c == true), shown_video_right=int(judged["pred"] == true),
                   shown_as_official=int(official), windows_used=n_used, windows_wrong=n_wrong)
        yield np.asarray(canvas)[:, :, ::-1].copy(), rec


def cards(plan):
    def counts(sc):
        stem = next(p.stem for p in sorted(COORDS.glob("*.npz")) if p.stem.split("_")[1] == sc["shot"])
        judged, wins = F8.ledger(PRED, stem, sc["model"], int(sc["seed"]))
        true = TRUE[stem.split("_")[3]]
        used = [int(np.argmax(v)) for v in wins.values() if v is not None]
        return judged["pred"] == true, len(used), sum(u != true for u in used), sc["first_tick"] / V.FPS
    clips = {s["group"]: s for s in plan["scenes"] if s["kind"] == "clip"}
    o, c = clips["failure_official"], clips["failure_comparison"]
    ok1, n1, w1, t1 = counts(o)
    ok2, n2, w2, _ = counts(c)
    assert ok1 and not ok2 and w1 > 0, "the stored results are not what the failure scenes say"
    eo, ec = EPOCHS["epochs"][o["model"]][str(o["seed"])], EPOCHS["epochs"][c["model"]][str(c["seed"])]
    return dict(
        intro=card([("MOTION LAB", 104, WHITE, True), ("3D 관절 좌표로 네 가지 운동 분류하기", 50, WHITE, False),
                    ("학습에 쓰지 않은 직접 촬영 영상을 녹화한 뒤 분석한 화면입니다 (실시간 아님)", 32, GREY, False),
                    ("순서: 정상 사례 4개 → 실패 사례 2개", 32, GREY, False)], chips=True),
        fail1=card([("실패 사례 1 · 공식 모델 %s (시드 %d)" % (o["model"], o["seed"]), 60, WHITE, True),
                    ("영상 전체 판정은 정답이지만, 2초 창 %d개 중 %d개를 틀렸습니다" % (n1, w1), 40, AMBER, False),
                    ("앉아서 한 Shoulder Press · 측면 촬영 · 원본 영상의 %.0f초부터 끝까지" % t1, 32, GREY, False)]),
        fail2=card([("실패 사례 2 · 비교 모델 %s (시드 %d) — 공식 모델이 아닙니다" % (c["model"], c["seed"]), 56, AMBER, True),
                    ("같은 영상의 같은 구간입니다. 이 모델은 영상 전체 판정을 틀렸습니다 (2초 창 %d개 중 %d개 오답)" % (n2, w2), 36, WHITE, False),
                    ("공식 모델과 학습 시드, 학습 Epoch 수가 다릅니다 (시드 %d·%d Epoch / 공식: 시드 %d·%d Epoch)" % (c["seed"], ec, o["seed"], eo), 32, GREY, False)]))


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=str(ROOT / "config/F09_DEMO_PLAN.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="DEMO")
    ap.add_argument("--diagnostics", action="store_true", help="add one line of joint angle / wrist height with the per-model input note")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    assert (ROOT / "results/restricted").resolve() in out.parents, "demo output shows the recorded person: keep it under results/restricted/"
    out.mkdir(parents=True, exist_ok=True)
    mp4 = out / (a.name + ".mp4")
    assert not mp4.exists(), "output exists: %s" % mp4
    plan = json.loads(Path(a.plan).read_text())
    texts = cards(plan)
    writer = cv2.VideoWriter(str(mp4), cv2.CAP_AVFOUNDATION, cv2.VideoWriter_fourcc(*"avc1"), OUT_FPS, (W, H))
    assert writer.isOpened(), "cannot open the H.264 writer"
    n, rows, scenes = 0, [], []
    n_clip = sum(s["kind"] == "clip" for s in plan["scenes"])
    idx = 0
    for sc in plan["scenes"]:
        start = n
        if sc["kind"] == "card":
            img = texts[sc["id"]]
            for _ in range(int(round(sc["seconds"] * OUT_FPS))):
                writer.write(img)
                n += 1
        else:
            idx += 1
            for img, rec in clip_frames(sc, idx, n_clip, a.diagnostics):
                rec.update(out_frame_first=n, out_frame_last=n + REPEAT - 1)
                for _ in range(REPEAT):
                    writer.write(img)
                    n += 1
                rows.append(rec)
        scenes.append(dict(sc, out_frame_first=start, out_frame_last=n - 1, out_start_s=start / OUT_FPS, out_end_s=n / OUT_FPS))
        print(sc["id"], "frames", n - start, flush=True)
    writer.release()
    with open(out / (a.name + "_TICKS.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / (a.name + "_SCENES.json")).write_text(json.dumps(dict(frames=n, fps=OUT_FPS, seconds=n / OUT_FPS, size=[W, H], scenes=scenes),
                                                            ensure_ascii=False, indent=1))
    print(json.dumps(dict(frames=n, seconds=round(n / OUT_FPS, 3), ticks=len(rows))))


if __name__ == "__main__":
    main()

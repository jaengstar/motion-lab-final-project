"""Offline visualization of one recorded video with one frozen model (default: official R-S42).

Per 15 Hz tick: the frame with the 2D MediaPipe skeleton, joint angles and relative wrist height
(auxiliary display; R does not use them as input), the 4-class softmax of the most recent window
covering the tick, the whole-video judgment, input-quality values, and a window timeline.
Also writes a per-tick CSV. Quality values are shown, never used to drop or change predictions.
Not real-time: the video is decoded again after extraction and inference are done.
"""
import csv
from pathlib import Path
import numpy as np
from abd.base import require
from abd.features import geometry, NAMES
from abd import infer as I
from abd import video as V

LABELS = ["Squat", "Bicep Curl", "Shoulder Press", "Triceps Ext."]
COLORS = [(66, 135, 245), (52, 168, 83), (234, 140, 0), (171, 71, 188)]   # RGB per class
PANEL, H = 460, 720
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
EDGES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
         (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32), (15, 17), (15, 19),
         (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20), (0, 1), (1, 2), (2, 3), (3, 7), (0, 4),
         (4, 5), (5, 6), (6, 8), (9, 10))   # mediapipe POSE_CONNECTIONS


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def render(path, d, name, seed, mp4, tick_csv, orientation="strict"):
    import cv2
    from PIL import Image, ImageDraw
    I.setup()
    model = I.load(name, seed)
    r = I.predict(model, name, d["ids"], d["raw"])
    g, ok = geometry(d["raw"]) if len(d["ids"]) else (np.zeros((0, 10)), np.zeros(0, bool))
    row = {int(t): k for k, t in enumerate(d["ids"])}
    wins = [(s, p) for s, p, _ in r["windows"]]
    first, last = int(d["sampled"][0]), int(d["sampled"][-1])
    span = max(1, last - first + 1)
    f_big, f, f_small = _font(26), _font(20), _font(16)
    writer, rows = None, []
    q = list((11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28))
    for i, t, bgr in V.decode_ticks(path, orientation, "warn"):
        h0, w0 = bgr.shape[:2]
        scale = H / h0
        frame = cv2.resize(bgr, (int(round(w0 * scale)), H), interpolation=cv2.INTER_AREA)
        k = row.get(int(i))
        if k is not None:
            xy = d["img"][k] * [frame.shape[1], frame.shape[0]]
            good = np.isfinite(xy).all(1)                      # non-finite 2D points are not drawn
            pts = np.where(good[:, None], xy, 0).astype(int)
            for a, b in EDGES:
                if good[a] and good[b]:
                    cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 3, cv2.LINE_AA)
            for j in range(11, 33):
                if good[j]:
                    v = d["vis"][k, j]
                    c = int(255 * min(1.0, max(0.0, float(v)))) if np.isfinite(v) else 128
                    cv2.circle(frame, tuple(pts[j]), 5, (0, c, 255 - c) if np.isfinite(v) else (160, 160, 160), -1, cv2.LINE_AA)
        cover = [(s, p) for s, p in wins if s <= i < s + V.WINDOW]
        cur = cover[-1] if cover else None
        canvas = Image.new("RGB", (frame.shape[1] + PANEL, H), (24, 24, 28))
        canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (0, 0))
        dr = ImageDraw.Draw(canvas)
        x0, y = frame.shape[1] + 18, 14
        dr.text((x0, y), "%s-S%d  (오프라인 분석, 실시간 아님)" % (name, seed), font=f_small, fill=(200, 200, 200)); y += 26
        if r["pred"] >= 0:
            dr.text((x0, y), "영상 판정: %s  %.2f" % (LABELS[r["pred"]], max(r["prob"])), font=f_big, fill=COLORS[r["pred"]])
        else:
            dr.text((x0, y), "영상 판정: 무예측 (%s)" % r["reason"], font=f_big, fill=(220, 80, 80))
        y += 40
        dr.text((x0, y), "t = %.2f s  tick %d" % (t, i), font=f_small, fill=(200, 200, 200)); y += 24
        if cur and cur[1] is not None:
            dr.text((x0, y), "현재 창 %.1f–%.1f s softmax" % (cur[0] / 15, (cur[0] + V.WINDOW) / 15), font=f, fill=(230, 230, 230)); y += 28
            for c in range(4):
                p = float(cur[1][c])
                dr.rectangle([x0 + 150, y + 4, x0 + 150 + int(260 * p), y + 20], fill=COLORS[c])
                dr.text((x0, y), "%s %.2f" % (LABELS[c], p), font=f_small, fill=(230, 230, 230)); y += 26
        else:
            dr.text((x0, y), "이 시점을 덮는 유효 창 없음" if not cur else "창 제외 (무효 입력)", font=f, fill=(220, 160, 80)); y += 132
        y += 6
        dr.text((x0, y), "보조 표시 (R의 입력 아님)", font=f, fill=(160, 200, 255)); y += 28
        if k is not None and ok[k]:
            a = g[k] * 1.0
            for lab, c1, c2 in (("팔꿈치", 0, 1), ("어깨", 2, 3), ("고관절", 4, 5), ("무릎", 6, 7)):
                dr.text((x0, y), "%s각 L %5.0f°  R %5.0f°" % (lab, 180 * a[c1], 180 * a[c2]), font=f_small, fill=(220, 220, 220)); y += 22
            dr.text((x0, y), "손목 상대 높이 h  L %.2f  R %.2f" % (a[8], a[9]), font=f_small, fill=(220, 220, 220)); y += 22
        else:
            dr.text((x0, y), "자세 미검출" if k is None else "기하 무효 프레임", font=f_small, fill=(220, 80, 80)); y += 110
        y += 8
        dr.text((x0, y), "입력 품질", font=f, fill=(160, 200, 255)); y += 28
        vis = inside = None
        if k is not None:
            vq, iq = d["vis"][k, q], d["img"][k, q]
            fi = np.isfinite(iq).all(-1)
            vis = float(vq[np.isfinite(vq)].mean()) if np.isfinite(vq).any() else None
            inside = float(((iq >= 0) & (iq <= 1)).all(-1)[fi].mean()) if fi.any() else None
        dr.text((x0, y), "검출 %s  가시성12 %s  화면 안 %s" % ("예" if k is not None else "아니오",
                "%.2f" % vis if vis is not None else "-", "%.2f" % inside if inside is not None else "-"),
                font=f_small, fill=(220, 220, 220)); y += 22
        dr.text((x0, y), "유효 창 %d / 전체 %d  (제외 %d)" % (r["used"], r["total"], r["excluded"]), font=f_small, fill=(220, 220, 220)); y += 22
        # timeline: one bar per window (colour = window argmax), cursor at current tick
        ty = H - 60
        x1, x2 = x0, canvas.width - 18
        dr.text((x1, ty - 22), "창 타임라인", font=f_small, fill=(200, 200, 200))
        for s, p in wins:
            a_ = x1 + (x2 - x1) * (s - first) / span
            b_ = x1 + (x2 - x1) * (s + V.WINDOW - first) / span
            lane = ((s - first) // V.STRIDE) % 2
            col = COLORS[int(np.argmax(p))] if p is not None else (90, 90, 90)
            dr.rectangle([a_, ty + 4 + 14 * lane, b_, ty + 16 + 14 * lane], fill=col)
        cx = x1 + (x2 - x1) * (i - first) / span
        dr.line([cx, ty, cx, ty + 36], fill=(255, 255, 255), width=2)
        img = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        if writer is None:
            writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), V.FPS, (img.shape[1], img.shape[0]))
            require(writer.isOpened(), "cannot open video writer")
        writer.write(img)
        rec = dict(tick=int(i), t=round(float(t), 6), detected=int(k is not None),
                   window_start="" if not cur else cur[0],
                   **{"win_p%d" % c: ("" if not cur or cur[1] is None else float(cur[1][c])) for c in range(4)},
                   video_pred=r["pred"], vis12=("" if vis is None else vis), in_frame=("" if inside is None else inside))
        for c, n in enumerate(NAMES):
            rec[n] = float(g[k, c]) if k is not None and ok[k] else ""
        rows.append(rec)
    writer.release()
    with open(tick_csv, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return dict(frames=len(rows), pred=r["pred"], prob=r["prob"], windows=r["total"], used=r["used"])

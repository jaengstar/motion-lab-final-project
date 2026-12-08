"""Video -> 15 Hz PTS grid -> MediaPipe Pose World landmarks (evaluation path only).

Mirrors, without change in the computation, the extraction that produced the development
coordinates (motion-lab-v4.0/fp04/scripts/extract.py, settings in fp04/internal/settings.json)
and the deployed reader (fp_final/repo/motion-lab-final/motion.py: tick, sample, starts,
rotation handling). Read-only copies of the logic; the originals are not imported or changed.

    decode (OpenCV FFMPEG, 1 thread)          -> (PTS from first frame, BGR)
    rotation metadata: strict | upright | stored (phone portrait videos: upright)
    15 Hz grid: per tick the frame nearest to k/15 s; exact half-way frames are not used
    MediaPipe Pose 0.10.21, model_complexity 2, smooth_landmarks, det/track confidence 0.5/0.5,
    graph timestamp = frame PTS in microseconds
    World landmarks (x, -y, z) metres float32 (the model input), plus visibility and the
    normalized image landmarks (x, y) used only for quality records and the 2D skeleton overlay.

Completeness check (F07 edit-list fix): every frame the container tells a player to present must be
decoded. Without an edit list that is every stored frame, as before. A clip saved by a phone's trim
tool keeps a few extra frames around the chosen part and an edit list that names the part; for such a
file the decoded frames must be the frames inside the edit: the same number, and each decoded time
nearer to its own frame's time in the container than to a neighbouring frame's.

No interpolation, no frame synthesis, no smoothing beyond MediaPipe's own.
"""
import hashlib, inspect, struct
from pathlib import Path
import numpy as np

FPS, WINDOW, STRIDE, JOINTS = 15, 30, 15, 33
HEAVY = "59e42d71bcd44cbdbabc419f0ff76686595fd265419566bd4009ef703ea8e1fe"
SETTINGS = dict(mediapipe="0.10.21", opencv="4.11.0", numpy="1.26.4", model_complexity=2,
                static_image_mode=False, smooth_landmarks=True, min_detection_confidence=0.5,
                min_tracking_confidence=0.5, fps=FPS, model_sha256=HEAVY,
                graph_time="source PTS (from first frame) rounded to microseconds",
                xyz="world metres x,-y,z", decoder="cv2.CAP_FFMPEG, CAP_PROP_N_THREADS 1, cv2.setNumThreads(1)")
ORIENTATIONS = ("strict", "upright", "stored")
SUFFIXES = (".mp4", ".mov", ".m4v", ".avi", ".mkv")


class VideoError(ValueError):
    pass


def check(ok, msg):
    if not ok:
        raise VideoError(msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- edit list: the frames the container tells a player to present ------------------------------
_CONTAINERS = (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts")
_MAX_SAMPLES = 10_000_000
_SOURCES = {}          # id(capture) -> file path; set by open_video, taken once by frames


def _boxes(f, start, end):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        size, kind = struct.unpack(">I4s", f.read(8))
        head = 8
        if size == 1:
            size, head = struct.unpack(">Q", f.read(8))[0], 16
        elif size == 0:
            size = end - pos
        if size < head or pos + size > end:
            raise struct.error("box size")
        yield kind, pos + head, pos + size
        pos += size


def _version(f):
    v = f.read(4)[0]
    if v not in (0, 1):
        raise struct.error("box version")
    return v


def _timescale(f):
    return (struct.unpack(">QQI", f.read(20)) if _version(f) == 1 else struct.unpack(">III", f.read(12)))[2]


def _table(f, fmt):
    f.read(4)
    n = struct.unpack(">I", f.read(4))[0]
    if n > _MAX_SAMPLES:
        raise struct.error("table size")
    return [struct.unpack(fmt, f.read(8)) for _ in range(n)]


def presentation(path):
    """What an MP4/MOV file tells a player to present, read from the container only (nothing is decoded).

    Returns None when there is no edit list, or when the layout is not the single case handled here
    (exactly one video track; one non-empty edit at normal speed, empty edits before it allowed; complete
    time tables). The caller then keeps the plain rule: decoded frames == stored frames.

    Otherwise dict(stored, count, times, near):
      stored  samples of the video track in the file
      count   frames inside the edit: media_time <= t < media_time + segment_duration, t = presentation time
              (ISO/IEC 14496-12 edit list; segment_duration is converted from the movie to the track time scale)
      times   seconds from the first presented frame, in presentation order
      near    half the smallest spacing between two presented frames in seconds: a decoded time within this
              distance of a frame's time belongs to that frame and to no other
    """
    movie, tracks = {}, []
    try:
        with open(path, "rb") as f:
            def walk(a, b, parent, t):
                for kind, s, e in _boxes(f, a, b):
                    f.seek(s)
                    if kind == b"mvhd":
                        movie["scale"] = _timescale(f)
                    elif kind == b"trak":
                        tracks.append({})
                        walk(s, e, kind, tracks[-1])
                    elif t is None:
                        if kind in _CONTAINERS:
                            walk(s, e, kind, t)
                    elif kind == b"mdhd":
                        t["scale"] = _timescale(f)
                    elif kind == b"hdlr" and parent == b"mdia":
                        f.read(8)
                        t["handler"] = f.read(4)
                    elif kind == b"elst":
                        v = _version(f)
                        n = struct.unpack(">I", f.read(4))[0]
                        if n > 4096:
                            raise struct.error("edit list size")
                        t["edits"] = [struct.unpack(">QqI", f.read(20)) if v == 1 else struct.unpack(">IiI", f.read(12))
                                      for _ in range(n)]
                    elif kind == b"stts":
                        t["stts"] = _table(f, ">II")
                    elif kind == b"ctts":
                        t["ctts"] = _table(f, ">Ii")
                    elif kind in _CONTAINERS:
                        walk(s, e, kind, t)
            walk(0, Path(path).stat().st_size, None, None)
    except (OSError, struct.error, IndexError):
        return None
    video = [t for t in tracks if t.get("handler") == b"vide"]
    if len(video) != 1:
        return None
    v = video[0]
    edits = [e for e in v.get("edits", []) if e[1] != -1]            # media_time -1: an empty edit (a start delay)
    if len(edits) != 1 or "stts" not in v or not movie.get("scale") or not v.get("scale"):
        return None
    duration, start, rate = edits[0]
    if rate != 1 << 16 or duration <= 0 or start < 0:
        return None
    if sum(n for n, _ in v["stts"]) > _MAX_SAMPLES:
        return None
    shift = [off for n, off in v.get("ctts", []) for _ in range(n)]
    shown, now = [], 0
    for n, delta in v["stts"]:
        for _ in range(n):
            shown.append(now + (shift[len(shown)] if len(shown) < len(shift) else 0))
            now += delta
    shown.sort()
    if any(b <= a for a, b in zip(shown, shown[1:])):
        return None
    scale, mscale = v["scale"], movie["scale"]
    inside = [t for t in shown if start * mscale <= t * mscale < start * mscale + duration * scale]
    times = np.asarray([(t - inside[0]) / scale for t in inside], np.float64)
    return dict(stored=len(shown), count=len(inside), times=times,
                near=float(np.diff(times).min() / 2) if len(times) > 1 else 0.5 / scale)


# --- grid and windows (motion.py, unchanged logic) -------------------------------------------
def tick(seconds):
    t = seconds * FPS
    return round(t) if abs(t - round(t)) < 0.5 - 1e-8 else None


def sample(frames):
    """(pts, frame) stream -> (tick, pts, frame), one frame per tick, nearest to the grid."""
    pending, last = None, -1
    for pts, frame in frames:
        check(np.isfinite(pts) and pts > last and pts >= 0, "abnormal PTS")
        last = pts
        i = tick(pts)
        if i is None:
            continue
        if pending and i != pending[0]:
            yield pending
            pending = None
        if pending is None or abs(pts - i / FPS) < abs(pending[1] - i / FPS):
            pending = (i, pts, frame)
    if pending:
        yield pending


def starts(ids):
    """Window start ticks inside contiguous detected-tick runs (30 long, stride 15)."""
    out, previous, first = [], -2, None
    for i in ids:
        i = int(i)
        check(i >= 0 and i > previous, "tick order")
        if i != previous + 1:
            first = i
        if i - first >= WINDOW - 1 and (i - first - (WINDOW - 1)) % STRIDE == 0:
            out.append(i - (WINDOW - 1))
        previous = i
    return out


# --- decoding --------------------------------------------------------------------------------
def _cv2():
    import cv2
    cv2.setNumThreads(1)
    return cv2


def open_video(path):
    cv2 = _cv2()
    path = Path(path)
    check(path.is_file(), "video not found: %s" % path.name)
    check(path.suffix.lower() in SUFFIXES, "unsupported suffix: %s" % path.suffix)
    cap = cv2.VideoCapture(str(path.resolve()), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    check(cap.isOpened(), "cannot open video: %s" % path.name)
    _SOURCES[id(cap)] = path
    return cv2, cap


def rotation_flag(cv2, degrees):
    degrees = int(round(degrees)) % 360
    if degrees == 0:
        return None
    table = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    check(degrees in table, "unsupported rotation %d" % degrees)
    return table[degrees]


def frames(cv2, cap, info, orientation="strict", frame_count="strict"):
    """Yield (seconds from first frame, BGR). Fills info with decode/rotation diagnostics."""
    check(orientation in ORIENTATIONS and frame_count in ("strict", "warn"), "option")
    source = _SOURCES.pop(id(cap), None)
    meta = int(round(cap.get(cv2.CAP_PROP_ORIENTATION_META))) % 360
    auto = bool(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO))
    turn = None
    if meta and not auto:
        check(orientation != "strict",
              "rotation metadata %d deg: choose --orientation upright (as displayed) or stored" % meta)
        if orientation == "upright":
            turn = rotation_flag(cv2, meta)
    info.update(rotation_meta=meta, auto_rotated=auto, rotation_applied=turn is not None,
                orientation=orientation, container_fps=float(cap.get(cv2.CAP_PROP_FPS)))
    count, shape, origin, stamps = 0, None, None, []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if turn is not None:
            bgr = cv2.rotate(bgr, turn)
        pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if count == 0:
            origin, shape = pts, bgr.shape[:2]
        count += 1
        stamps.append(pts - origin)
        yield pts - origin, bgr
    stored = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    plan = presentation(source) if source is not None else None
    if plan is not None and plan["stored"] != stored:
        plan = None                                   # container reading and decoder disagree: plain rule
    if plan is None:
        expected, time_error = stored, None
        wrong_count = bool(expected > 0 and count != expected)
        wrong_time = False
    else:
        expected = plan["count"]
        wrong_count = count != expected
        time_error = None if wrong_count or not count else float(np.abs(np.asarray(stamps) - plan["times"]).max())
        wrong_time = time_error is not None and not time_error < plan["near"]
    gaps = np.diff(stamps) if len(stamps) > 1 else np.zeros(1)
    info.update(decoded_frames=count, reported_frames=expected, stored_frames=stored,
                edit_list_frames=None if plan is None else plan["count"], edit_list_time_error_s=time_error,
                frame_time_mismatch=bool(wrong_time),
                frame_count_mismatch=bool(wrong_count or wrong_time),   # decoded frames are not the presented frames
                width=int(shape[1]) if shape else 0, height=int(shape[0]) if shape else 0,
                duration_s=float(stamps[-1]) if stamps else 0.0,
                mean_fps=float((len(stamps) - 1) / stamps[-1]) if len(stamps) > 1 and stamps[-1] > 0 else None,
                max_gap_s=float(gaps.max()), min_gap_s=float(gaps.min()))
    check(count > 0, "no decodable frame")
    if frame_count == "strict":
        check(not wrong_count, "decoded %d frames, container says %d" % (count, expected))
        check(not wrong_time, "decoded frame times differ from the edit list (largest difference %s s)" % time_error)


def decode_ticks(path, orientation="strict", frame_count="strict"):
    """Decode only (no pose): yield (tick, pts, BGR) on the 15 Hz grid. Used by the visualizer."""
    cv2, cap = open_video(path)
    info = {}
    try:
        for i, t, bgr in sample(frames(cv2, cap, info, orientation, frame_count)):
            yield i, t, bgr
    finally:
        cap.release()


# --- pose ------------------------------------------------------------------------------------
def environment():
    import mediapipe as mp
    from mediapipe.python.solution_base import SolutionBase
    cv2 = _cv2()
    check(mp.__version__ == SETTINGS["mediapipe"] and cv2.__version__ == SETTINGS["opencv"]
          and np.__version__ == SETTINGS["numpy"],
          "environment: need mediapipe %s / opencv %s / numpy %s" % (SETTINGS["mediapipe"], SETTINGS["opencv"], SETTINGS["numpy"]))
    asset = Path(mp.__file__).parent / "modules/pose_landmark/pose_landmark_heavy.tflite"
    check(asset.is_file() and sha(asset) == HEAVY,
          "pose_landmark_heavy.tflite missing or hash mismatch: run `python -m abd.video --fetch-heavy` "
          "(MediaPipe's own download from its official asset URL), then the hash is checked")
    check("self._simulated_timestamp += 33333" in inspect.getsource(SolutionBase.process),
          "MediaPipe SolutionBase clock changed")
    return mp, cv2


def landmarks(world, image=None):
    """MediaPipe landmark lists -> (World xyz (33,3) float32, visibility (33,), image xy (33,2)).

    A wrong structure (not 33 landmarks) is a technical error and stops extraction. Non-finite values
    inside a correct structure are kept as they are (no interpolation, no replacement) and handled by
    the preregistered invalid-input policy downstream (F02_FEATURE_SPEC 4; F07-P1-02).
    """
    world = list(world)
    check(len(world) == JOINTS, "landmark structure: %d world landmarks" % len(world))
    xyz = np.asarray([[p.x, -p.y, p.z] for p in world], np.float32)
    v = np.asarray([p.visibility for p in world], np.float32)
    if image is None:
        xy = np.full((JOINTS, 2), np.nan, np.float32)
    else:
        image = list(image)
        check(len(image) == JOINTS, "landmark structure: %d image landmarks" % len(image))
        xy = np.asarray([[p.x, p.y] for p in image], np.float32)
    check(xyz.shape == (JOINTS, 3) and v.shape == (JOINTS,) and xy.shape == (JOINTS, 2), "landmark structure")
    return xyz, v, xy


def extract(path, orientation="strict", frame_count="strict"):
    """One video -> dict of arrays. raw/vis/img rows exist only for ticks with a detected pose."""
    mp, cv2 = environment()
    path = Path(path)
    cv2, cap = open_video(path)
    info = dict(file=path.name, bytes=path.stat().st_size, sha256=sha(path))
    sampled, sampled_pts, ids, pts, raw, vis, img, nonfinite = [], [], [], [], [], [], [], []
    try:
        with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                    min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            for i, t, bgr in sample(frames(cv2, cap, info, orientation, frame_count)):
                sampled.append(i)
                sampled_pts.append(t)
                us = round(t * 1e6)
                pose._simulated_timestamp = us - 33333
                out = pose.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                check(pose._simulated_timestamp == us, "MediaPipe clock")
                if out.pose_world_landmarks:
                    xyz, v, xy = landmarks(out.pose_world_landmarks.landmark,
                                           out.pose_landmarks.landmark if out.pose_landmarks else None)
                    if not np.isfinite(xyz).all():
                        nonfinite.append(i)
                    ids.append(i)
                    pts.append(t)
                    raw.append(xyz.ravel())
                    vis.append(v)
                    img.append(xy)
    finally:
        cap.release()
    ids = np.asarray(ids, np.int32)
    info.update(nonfinite_world_ticks=len(nonfinite), nonfinite_world_tick_list=nonfinite[:50])
    return dict(
        sampled=np.asarray(sampled, np.int32), sampled_pts=np.asarray(sampled_pts, np.float64),
        ids=ids, pts=np.asarray(pts, np.float64),
        raw=np.asarray(raw, np.float32).reshape(-1, 99), vis=np.asarray(vis, np.float32).reshape(-1, JOINTS),
        img=np.asarray(img, np.float32).reshape(-1, JOINTS, 2),
        starts=np.asarray(starts(ids), np.int32), info=info)


def heavy_status():
    import mediapipe as mp
    asset = Path(mp.__file__).parent / "modules/pose_landmark/pose_landmark_heavy.tflite"
    return dict(path=str(asset), exists=asset.is_file(), sha256=sha(asset) if asset.is_file() else None,
                expected=HEAVY, ok=asset.is_file() and sha(asset) == HEAVY)


if __name__ == "__main__":
    import argparse, json
    a = argparse.ArgumentParser(prog="python -m abd.video")
    a.add_argument("--check-heavy", action="store_true", help="report the Heavy model file and its SHA-256")
    a.add_argument("--fetch-heavy", action="store_true",
                   help="let MediaPipe download the Heavy model from its official URL if missing, then check the hash")
    x = a.parse_args()
    if x.fetch_heavy:
        import mediapipe as mp
        mp.solutions.pose.Pose(model_complexity=2).close()   # MediaPipe download_utils: storage.googleapis.com/mediapipe-assets/
    st = heavy_status()
    print(json.dumps(st, indent=1))
    raise SystemExit(0 if st["ok"] else 1)

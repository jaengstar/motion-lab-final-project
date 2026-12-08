"""제출 저장소만으로 실행되는 시험. 영상, 가상환경 밖의 파일, 인터넷이 필요 없다.

실행: .venv/bin/python -m unittest discover -s tests -v
"""
import csv, hashlib, re, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from abd import infer as I
from abd.base import DEV, cfg, development, digest
from abd.features import FRAME_DIM, e02, frame_input, geometry
from abd.models import build, mode, params
from abd.video import WINDOW, STRIDE, starts


def pose():
    """서 있는 자세 (m, y가 위쪽). 관절 번호는 MediaPipe Pose 33개."""
    p = np.zeros((33, 3))
    p[11], p[12] = (0.2, 1.4, 0), (-0.2, 1.4, 0)          # 어깨
    p[13], p[14] = (0.2, 1.1, 0), (-0.2, 1.1, 0)          # 팔꿈치
    p[15], p[16] = (0.2, 0.8, 0), (-0.2, 0.8, 0)          # 손목
    p[23], p[24] = (0.1, 0.9, 0), (-0.1, 0.9, 0)          # 엉덩이
    p[25], p[26] = (0.1, 0.5, 0), (-0.1, 0.5, 0)          # 무릎
    p[27], p[28] = (0.1, 0.1, 0), (-0.1, 0.1, 0)          # 발목
    p[31], p[32] = (0.1, 0.05, 0.1), (-0.1, 0.02, 0.1)    # 발끝
    return p


class Data(unittest.TestCase):
    def test_ledger(self):
        rows = development()                                # 해시, 468편, 창 12,026개를 함께 확인한다
        self.assertEqual(len(rows), 468)
        self.assertEqual(sum(int(r["n"]) for r in rows), 12026)
        self.assertEqual(len({r["group"] for r in rows}), 17)
        self.assertEqual(sorted({r["y"] for r in rows}), ["0", "1", "2", "3"])

    def test_keypoint_files(self):
        rows = development()
        self.assertEqual(len(list(DEV.glob("*.npz"))), 468)
        for r in rows:
            self.assertEqual(digest(DEV / (r["id"] + ".npz")), r["cache"], r["id"])

    def test_groups_do_not_cross_roles(self):
        rows = development()
        for k in (1, 2, 3, 4):
            role = {}
            for r in rows:
                role.setdefault(r["g%d" % k], set()).add(r["group"])
            self.assertEqual(set(role), {"train", "val", "oof"})
            self.assertFalse(role["train"] & role["oof"])
            self.assertFalse(role["train"] & role["val"])
            self.assertFalse(role["val"] & role["oof"])


class Features(unittest.TestCase):
    def test_angles(self):
        p = pose()
        g, ok = geometry(p.reshape(1, 99))
        self.assertTrue(ok[0])
        self.assertAlmostEqual(float(g[0, 0]), 1.0, places=6)       # 편 팔: 180도 -> 1.0
        p[15] = (0.5, 1.1, 0)                                       # 왼쪽 팔꿈치를 직각으로
        g, ok = geometry(p.reshape(1, 99))
        self.assertAlmostEqual(float(g[0, 0]), 0.5, places=6)       # 90도 -> 0.5
        self.assertAlmostEqual(float(g[0, 1]), 1.0, places=6)       # 오른쪽은 그대로

    def test_wrist_height(self):
        p = pose()
        p[15] = (0.2, 1.4, 0)                                       # 손목이 어깨 높이 -> 1
        p[16] = (-0.2, 0.9, 0)                                      # 손목이 엉덩이 높이 -> 0
        g, ok = geometry(p.reshape(1, 99))
        self.assertAlmostEqual(float(g[0, 8]), 1.0, places=6)
        self.assertAlmostEqual(float(g[0, 9]), 0.0, places=6)

    def test_invalid_frame(self):
        p = pose()
        p[13] = p[11]                                               # 길이 0인 벡터 -> 계산 불가
        g, ok = geometry(p.reshape(1, 99))
        self.assertFalse(ok[0])
        self.assertTrue(np.isnan(g).all())

    def test_height_correction(self):
        x = pose().reshape(1, 99).astype(np.float32)
        y = e02(x).reshape(33, 3)
        self.assertAlmostEqual(float(y[32, 1]), 0.0, places=6)      # 더 낮은 발끝이 0이 된다
        self.assertAlmostEqual(float(y[11, 1]), 1.38, places=5)
        np.testing.assert_array_equal(y[:, [0, 2]], x.reshape(33, 3)[:, [0, 2]])

    def test_input_sizes(self):
        x = np.tile(pose().reshape(1, 99), (30, 1)).astype(np.float32)
        for m, d in FRAME_DIM.items():
            a, ok = frame_input(m, x)
            self.assertEqual(a.shape, (30, d))
            self.assertTrue(ok.all())


class Windows(unittest.TestCase):
    def test_window_starts(self):
        self.assertEqual((WINDOW, STRIDE), (30, 15))
        self.assertEqual(starts(range(60)), [0, 15, 30])
        self.assertEqual(starts(range(29)), [])
        ids = list(range(0, 40)) + list(range(45, 80))               # 검출이 끊기면 끊긴 곳을 넘는 창은 없다
        self.assertEqual(starts(ids), [0, 45])


class Models(unittest.TestCase):
    def test_parameter_counts(self):
        want = {"K1": 388804, "R": 388804, "G": 47044, "H": 427204}
        for name, n in want.items():
            self.assertEqual(params(build(name)), n, name)

    def test_checkpoints_match_inventory(self):
        inv = I.inventory()
        self.assertEqual(len(inv), 12)
        for (name, seed), r in inv.items():
            self.assertEqual(digest(ROOT / r["checkpoint"]), r["sha256"], "%s-S%d" % (name, seed))
        self.assertEqual(len(I.load_all()), 12)

    def test_official_model_predictions(self):
        """최종 모델 R 시드 42가 개발 468편에 내는 예측이 저장된 값과 같은지 본다 (학습 자료라 평가는 아니다)."""
        I.setup()
        rows = development()
        model = I.load("R", 42)
        with np.load(ROOT / "models" / "final" / "R-S42_devpred.npz") as z:
            ids, pred, prob = list(z["video_id"]), z["video_pred"], z["video_prob"]
        got_pred, got_prob = [], []
        for r in rows:
            with np.load(DEV / (r["id"] + ".npz")) as z:
                out = I.predict(model, "R", z["ids"], z["raw"])
            self.assertEqual(out["used"], int(r["n"]))
            got_pred.append(out["pred"])
            got_prob.append(out["prob"])
        self.assertEqual([r["id"] for r in rows], ids)
        np.testing.assert_array_equal(np.array(got_pred), pred)
        np.testing.assert_allclose(np.array(got_prob), prob, atol=1e-6)
        same = bool(np.array_equal(np.array(got_prob), prob))
        print("\n    R-S42 개발 예측: 468편 판정 일치, 확률은 %s" % ("완전히 같음" if same else "차이가 0.000001보다 작음 (창을 묶는 크기가 학습 때와 달라서 생기는 차이)"))


class Repository(unittest.TestCase):
    def test_no_videos_or_personal_paths(self):
        bad = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")
        skip = {".git", ".venv", "__pycache__", "results/restricted", "runs", "repro_check"}
        home = re.compile("/" + "Users/|/" + "home/")
        for p in ROOT.rglob("*"):
            rel = p.relative_to(ROOT)
            if any(str(rel).startswith(s) or s in rel.parts for s in skip) or p.is_dir():
                continue
            self.assertNotIn(p.suffix.lower(), bad, str(rel))
            if p.suffix in (".py", ".md", ".txt", ".csv", ".json", ".sh"):
                self.assertIsNone(home.search(p.read_text(encoding="utf-8-sig")), str(rel))

    def test_evaluation_names_are_refused(self):
        from abd import evaluate as E
        with self.assertRaises(ValueError):
            E.probe_videos(["ABD30_T01_HOME_SQ_F.MOV"])
        with self.assertRaises(ValueError):
            E.out_dir("somewhere_else")


if __name__ == "__main__":
    unittest.main(verbosity=2)

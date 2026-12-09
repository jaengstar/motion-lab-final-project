"""F11 실험 5: 분류기만 시간축 1D-CNN으로 바꾼 개발 교차검증 (docs/F11_PREREG_EXP5.md).

abd/ 와 config/ 는 고치지 않는다. abd.run.run()을 그대로 부르고, 실행 중 메모리에서만
  - 결과 폴더(abd.run.RUNS)를 runs_f11/ 로 돌리고
  - 모델 이름 "CNN"을 설정 사전에 더하고(입력 "raw", 파일은 그대로)
  - build()가 "CNN"일 때 아래 TemporalCNN을 만들게 한다.
학습·검증·OOF·Epoch 선택·영상 판정 코드는 R과 같은 abd/engine.py, abd/data.py, abd/metrics.py다.

usage:
  python tools/f11_exp5.py check            # R F1 S42 를 runs_f11/ 에 다시 돌려 runs/R-F1-S42 와 비교
                                            # (먼저 python -m abd.run R,1,42 로 runs/R-F1-S42 를 만들어 둘 것)
  python tools/f11_exp5.py run CNN,1,42 ... # 1D-CNN 런
  python tools/f11_exp5.py params           # 파라미터 수
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
import abd.run as RUN
import abd.engine as ENG
import abd.models as MOD
from abd.base import ROOT, RUNS, cfg, require

OUT = ROOT / "runs_f11"
R_PARAMS = 388804


class TemporalCNN(nn.Module):
    """(B, 30, 99) -> Conv1d over time (channels = 99 coordinates) -> mean over time -> 64 -> 4."""

    def __init__(self, inputs=99, ch=160, k=5, h2=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(inputs, ch, k, padding=k // 2), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k // 2), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k // 2), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(ch, h2), nn.ReLU(), nn.Linear(h2, 4))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))      # (B, ch, 30)
        return self.head(h.mean(dim=2))       # 시간축 평균


_mlp_build = MOD.build


def build(name):
    if name == "CNN":
        return TemporalCNN()
    return _mlp_build(name)


def install():
    cfg["models"].setdefault("CNN", {"input": "raw", "frame_dim": 99, "hidden": None,
                                     "expected_params": None, "role": "F11 exp5 (post-selection)"})
    RUN.RUNS = OUT
    RUN.build = build
    ENG.build = build
    OUT.mkdir(exist_ok=True)


def params():
    m = TemporalCNN()
    n = sum(t.numel() for t in m.parameters())
    return dict(cnn=n, r=R_PARAMS, ratio=n / R_PARAMS,
                layers={k: int(v.numel()) for k, v in m.state_dict().items()})


def check():
    """R F1 S42 를 같은 실행기로 다시 돌려 기존 runs/R-F1-S42 와 비트 단위 비교."""
    install()
    RUN.run("R", 1, 42)
    a, b = OUT / "R-F1-S42", RUNS / "R-F1-S42"
    res = {}
    for f in ("selected.pt", "final.pt"):
        x = torch.load(a / f, map_location="cpu", weights_only=True)
        y = torch.load(b / f, map_location="cpu", weights_only=True)
        res[f + "_epoch_equal"] = x["epoch"] == y["epoch"]
        res[f + "_tensors_equal"] = all(
            x["model"][k].numpy().tobytes() == y["model"][k].numpy().tobytes() for k in y["model"]) \
            and list(x["model"]) == list(y["model"])
        res[f + "_key_diff"] = sorted(k for k in y["key"] if x["key"].get(k) != y["key"][k])
    ha = json.loads((a / "oof.json").read_text()); hb = json.loads((b / "oof.json").read_text())
    drop = ("train_seconds", "val_seconds")
    res["history_equal_excl_time"] = [{k: v for k, v in h.items() if k not in drop} for h in ha["history"]] == \
                                     [{k: v for k, v in h.items() if k not in drop} for h in hb["history"]]
    res["best_epoch"] = [ha["best_epoch"], hb["best_epoch"]]
    res["oof_rows_equal"] = ha["rows"] == hb["rows"]
    res["oof_video_metrics_equal"] = ha["video"] == hb["video"]
    za, zb = np.load(a / "windows.npz"), np.load(b / "windows.npz")
    res["windows_npz_equal"] = all(za[k].tobytes() == zb[k].tobytes() for k in zb.files)
    va = json.loads((a / "validation.json").read_text()); vb = json.loads((b / "validation.json").read_text())
    va.pop("seconds", None); vb.pop("seconds", None)
    res["validation_equal_excl_time"] = va == vb
    ok = all(v for k, v in res.items() if k.endswith(("equal", "_equal_excl_time"))) and res["best_epoch"][0] == res["best_epoch"][1]
    res["bit_identical"] = bool(ok)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "params":
        print(json.dumps(params(), indent=1))
    elif cmd == "check":
        r = check()
        (ROOT / "results" / "F11").mkdir(parents=True, exist_ok=True)
        (ROOT / "results" / "F11" / "F11_R_RERUN_CHECK.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
        sys.exit(0 if r["bit_identical"] else 3)
    elif cmd == "run":
        install()
        for arg in sys.argv[2:]:
            n, f, s = arg.split(",")
            require(n == "CNN", "only CNN runs here")
            RUN.run(n, int(f), int(s))
    else:
        raise SystemExit(__doc__)

"""F11 실험 5 집계 (docs/F11_PREREG_EXP5.md 7절의 지표만).

읽는 것: runs/R-F<f>-S<s>/ (python -m abd.run R,<f>,<s> 로 만든 12런), runs_f11/CNN-F<f>-S<s>/ (tools/f11_exp5.py run),
         data/development.csv, data/development_view_filename.csv (공개 데이터 파일 이름의 방향 태그; 연구용 저장소의
         audit/DEV_VARIANT_KINEMATICS.csv 의 view_filename 열을 옮긴 것, results/F05/F05_VIEW_SUMMARY.csv 와 같은 태그).
         직접 촬영 30편과 MM-Fit 은 읽지 않는다.
쓰는 것: results/F11/ (집계), results/restricted/F11/ (영상 ID가 든 표).
usage: python tools/f11_analysis.py
"""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from abd.base import ROOT, RUNS, cfg, require, development
from abd.metrics import score, matrix, paired

SEEDS = cfg["training"]["seeds"]
SHORT = ["Squat", "Curl", "Press", "Ext"]
VIEWS = ["front", "diagonal", "side"]
OUT = ROOT / "results" / "F11"
RES = ROOT / "results" / "restricted" / "F11"
DIRS = {"R": RUNS, "CNN": ROOT / "runs_f11"}
PRESS, EXT = 2, 3


def load(model):
    dev = development()
    order = [r["id"] for r in dev]
    pooled, runs = {}, []
    for s in SEEDS:
        rows = {}
        for f in (1, 2, 3, 4):
            p = DIRS[model] / ("%s-F%d-S%d" % (model, f, s))
            st = json.loads((p / "status.json").read_text())
            require(st["state"] == "complete" and st["sealed_reads"] == 0, "incomplete run %s" % p)
            o = json.loads((p / "oof.json").read_text())
            for r in o["rows"]:
                require(r["id"] not in rows, "duplicate OOF")
                rows[r["id"]] = dict(r, fold=f)
            runs.append(dict(model=model, fold=f, seed=s, best_epoch=o["best_epoch"], parameters=o["parameters"],
                             oof_macro_f1=o["video"]["macro_f1"], seconds=round(st["seconds"], 1)))
        require(sorted(rows) == sorted(order), "OOF coverage")
        pooled[s] = [rows[i] for i in order]
    return pooled, runs


def cm(rows):
    return matrix([r["y"] for r in rows], [r["pred"] for r in rows])


def pe(m):
    return int(m[PRESS, EXT] + m[EXT, PRESS])


def pair_bootstrap(L, R, reps=10000, seed=404):
    """Press↔Ext 혼동 수 차이(3시드 합, L − R)의 연결 그룹 부트스트랩. paired()와 같은 재표본 규칙."""
    ref = L[SEEDS[0]]
    groups = sorted({r["group"] for r in ref})
    def per_group(side):
        return np.array([[pe(cm([r for r in side[s] if r["group"] == g])) for g in groups] for s in SEEDS]).sum(0)
    d = per_group(L) - per_group(R)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=reps)
    boot = w @ d
    return dict(difference=int(d.sum()), ci95=np.quantile(boot, [0.025, 0.975]).tolist(), groups=len(groups))


def wcsv(p, rows):
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def figure(cms, path, title_l="R (MLP, 최종 모델)", title_r="1D-CNN (실험 5)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    names = {f.name for f in font_manager.fontManager.ttflist}
    for n in ("Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic", "Noto Sans CJK KR"):
        if n in names:
            plt.rcParams["font.family"] = n
            break
    plt.rcParams.update({"axes.unicode_minus": False, "savefig.dpi": 220})
    ramp = LinearSegmentedColormap.from_list("blue", ["#FFFFFF", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    vmax = max(int(m[:4, :4][~np.eye(4, dtype=bool)].max()) for m in cms)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    for ax, m, t in zip(axes, cms, (title_l, title_r)):
        a = m[:, :4].astype(float)
        ax.imshow(np.where(np.eye(4, dtype=bool), 0, a), cmap=ramp, vmin=0, vmax=vmax)
        for i in range(4):
            for j in range(4):
                v = int(a[i, j])
                if i == j:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#EEF1F4", lw=0))
                    col = "#6B7785"
                else:
                    col = "white" if v > vmax * 0.55 else "#2F353D"
                ax.text(j, i, str(v), ha="center", va="center", fontsize=12, color=col,
                        fontweight="bold" if (i, j) in ((PRESS, EXT), (EXT, PRESS)) else "normal")
        for (i, j) in ((PRESS, EXT), (EXT, PRESS)):
            ax.add_patch(plt.Rectangle((j - .48, i - .48), .96, .96, fill=False, ec="#C8372D", lw=2))
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(SHORT); ax.set_yticklabels(SHORT)
        ax.set_xlabel("예측"); ax.set_ylabel("실제")
        ax.set_title("%s\nPress↔Ext %d건 · 오답 %d건" % (t, pe(m), int(m[:, :4].sum() - np.trace(m[:, :4]) + m[:, 4].sum())),
                     fontsize=11)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.text(0.5, -0.02, "개발 OOF 468편 × 시드 3개 합 · 대각선(정답)은 회색, 오답 칸만 색으로 진하기 표시 · 빨간 테두리 = Press↔Ext",
             ha="center", fontsize=9, color="#6B7785")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    pooled, runs = {}, []
    for m in ("R", "CNN"):
        pooled[m], r = load(m)
        runs += r
    view = {r["id"]: r["view_filename"] for r in csv.DictReader(open(ROOT / "data/development_view_filename.csv", encoding="utf-8-sig"))}

    # 혼동 행렬 3시드 합
    total = {m: sum(cm(pooled[m][s]) for s in SEEDS) for m in pooled}
    conf = []
    for m in ("R", "CNN"):
        for i, c in enumerate(SHORT):
            row = dict(model=m, true=c)
            row.update({"pred_" + SHORT[j]: int(total[m][i, j]) for j in range(4)})
            row.update(no_pred=int(total[m][i, 4]), total_3seeds=int(total[m][i].sum()))
            conf.append(row)
    wcsv(OUT / "F11_CONFUSION_3SEEDS.csv", conf)
    # F05 의 R 행과 같아야 한다 (기존 결과를 그대로 읽었는지 확인)
    f05 = [r for r in csv.DictReader(open(ROOT / "results/F05/F05_CONFUSION_3SEEDS.csv", encoding="utf-8-sig")) if r["model"] == "R"]
    for r in f05:
        i = SHORT.index(r["true"])
        require([int(r[k]) for k in ("pred_Squat", "pred_Curl", "pred_Press", "pred_Ext", "no_pred")] == total["R"][i].tolist(),
                "R confusion differs from F05")

    # 시드별
    seed_rows = []
    for m in ("R", "CNN"):
        for s in SEEDS:
            rows = pooled[m][s]
            sc = score([r["y"] for r in rows], [r["pred"] for r in rows], [r["group"] for r in rows])
            c = cm(rows)
            d = dict(model=m, seed=s, macro_f1=sc["macro_f1"], accuracy=sc["accuracy"],
                     correct=int(np.trace(c[:, :4])), press_ext=pe(c), ext_to_press=int(c[EXT, PRESS]),
                     press_to_ext=int(c[PRESS, EXT]), errors=int(len(rows) - np.trace(c[:, :4])))
            d.update({"recall_" + SHORT[k]: sc["recall"][k] for k in range(4)})
            d["best_epochs_F1-F4"] = "/".join(str(x["best_epoch"]) for x in runs if x["model"] == m and x["seed"] == s)
            seed_rows.append(d)
    wcsv(OUT / "F11_SEED_METRICS.csv", seed_rows)

    def mean(m, k):
        return float(np.mean([r[k] for r in seed_rows if r["model"] == m]))
    recall = []
    for k in range(4):
        a, b = mean("R", "recall_" + SHORT[k]), mean("CNN", "recall_" + SHORT[k])
        recall.append(dict(cls=SHORT[k], recall_R=a, recall_CNN=b, diff_pp=100 * (b - a), drop_over_3pp=(a - b) > 0.03))
    wcsv(OUT / "F11_CLASS_RECALL.csv", recall)

    bs = paired(pooled["CNN"], pooled["R"])
    pb = pair_bootstrap(pooled["CNN"], pooled["R"])
    per_seed_fewer = sum(
        next(r["press_ext"] for r in seed_rows if r["model"] == "CNN" and r["seed"] == s)
        < next(r["press_ext"] for r in seed_rows if r["model"] == "R" and r["seed"] == s) for s in SEEDS)
    pairwise = [dict(pair="CNN-R", macro_f1_diff_mean=bs["difference"][1], macro_f1_ci95_lo=bs["ci95"][0][1],
                     macro_f1_ci95_hi=bs["ci95"][1][1], accuracy_diff_mean=bs["difference"][0],
                     accuracy_ci95_lo=bs["ci95"][0][0], accuracy_ci95_hi=bs["ci95"][1][0],
                     press_ext_R=pe(total["R"]), press_ext_CNN=pe(total["CNN"]), press_ext_diff=pb["difference"],
                     press_ext_diff_ci95_lo=pb["ci95"][0], press_ext_diff_ci95_hi=pb["ci95"][1],
                     seeds_with_fewer_press_ext=per_seed_fewer, reps=10000, boot_seed=404, groups=pb["groups"])]
    wcsv(OUT / "F11_PAIRWISE.csv", pairwise)

    # 방향별
    vrows = []
    for m in ("R", "CNN"):
        for v in VIEWS:
            accs, f1s, pes = [], [], []
            for s in SEEDS:
                rows = [r for r in pooled[m][s] if view[r["id"]] == v]
                sc = score([r["y"] for r in rows], [r["pred"] for r in rows], [r["group"] for r in rows])
                accs.append(sc["accuracy"]); f1s.append(sc["macro_f1"]); pes.append(pe(cm(rows)))
            vrows.append(dict(model=m, view=v, videos=len(rows), accuracy_mean=float(np.mean(accs)),
                              macro_f1_mean=float(np.mean(f1s)), press_ext_3seeds=int(sum(pes))))
    wcsv(OUT / "F11_VIEW_SUMMARY.csv", vrows)
    wcsv(OUT / "F11_RUNS.csv", runs)

    # 영상별(제한 폴더)
    per = []
    for i, r0 in enumerate(pooled["R"][SEEDS[0]]):
        d = dict(id=r0["id"], group=r0["group"], view=view[r0["id"]], y=SHORT[r0["y"]])
        for m in ("R", "CNN"):
            d[m + "_correct_of_3"] = sum(pooled[m][s][i]["pred"] == r0["y"] for s in SEEDS)
            d[m + "_preds"] = "/".join(SHORT[pooled[m][s][i]["pred"]] for s in SEEDS)
        per.append(d)
    wcsv(RES / "F11_PER_VIDEO.csv", per)

    figure([total["R"], total["CNN"]], OUT / "F11_CONFUSION_SIDE_BY_SIDE.png")

    # 사전 등록 판정
    cnn_pe, r_pe = pe(total["CNN"]), pe(total["R"])
    if cnn_pe <= r_pe - 10 and per_seed_fewer >= 2:
        e1 = "줄었다"
    elif cnn_pe >= r_pe:
        e1 = "늘었거나 같다"
    else:
        e1 = "변화가 작아 판단 보류"
    lo, hi = bs["ci95"][0][1], bs["ci95"][1][1]
    summary = dict(
        prereg="docs/F11_PREREG_EXP5.md", final_model_unchanged="R-S42",
        parameters=dict(R=388804, CNN=runs[-1]["parameters"], ratio=runs[-1]["parameters"] / 388804),
        E5_1=dict(press_ext_R=r_pe, press_ext_CNN=cnn_pe, seeds_with_fewer=per_seed_fewer, verdict=e1,
                  ext_to_press=[int(total["R"][EXT, PRESS]), int(total["CNN"][EXT, PRESS])],
                  press_to_ext=[int(total["R"][PRESS, EXT]), int(total["CNN"][PRESS, EXT])],
                  diff_ci95=pb["ci95"]),
        E5_2=dict(recall=recall, any_drop_over_3pp=any(r["drop_over_3pp"] for r in recall)),
        E5_3=dict(macro_f1_R=mean("R", "macro_f1"), macro_f1_CNN=mean("CNN", "macro_f1"),
                  diff=bs["difference"][1], ci95=[lo, hi], verdict="차이가 분명하지 않다" if lo <= 0 <= hi else ("CNN이 높다" if lo > 0 else "CNN이 낮다")),
        errors_3seeds=dict(R=int(sum(r["errors"] for r in seed_rows if r["model"] == "R")),
                           CNN=int(sum(r["errors"] for r in seed_rows if r["model"] == "CNN"))),
        accuracy=dict(R=mean("R", "accuracy"), CNN=mean("CNN", "accuracy")),
        views=vrows,
    )
    (OUT / "F11_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

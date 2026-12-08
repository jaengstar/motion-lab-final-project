"""predictions_video.csv 를 읽어 영상별 예측을 사람이 읽기 쉽게 보여 준다.

사용법: .venv/bin/python examples/show_prediction.py results/restricted/<폴더>/pred/predictions_video.csv

정답 라벨을 받지 않으므로 맞았는지 틀렸는지는 표시하지 않는다.
"""
import csv, sys

NAMES = ["Squat", "Bicep Curl", "Shoulder Press", "Overhead Triceps Extension"]


def main(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for video in sorted({r["video"] for r in rows}):
        mine = [r for r in rows if r["video"] == video]
        mine.sort(key=lambda r: ((r["model"], r["seed"]) != ("R", "42"), r["model"], int(r["seed"])))
        print("영상:", video)
        for r in mine:
            tag = "최종 모델" if (r["model"], r["seed"]) == ("R", "42") else "비교 모델"
            if int(r["pred"]) < 0:
                print("  %-2s 시드 %-4s (%s)  예측 없음 (%s)" % (r["model"], r["seed"], tag, r["reason"]))
                continue
            print("  %-2s 시드 %-4s (%s)  %-27s 평균 Softmax 최댓값 %.3f  사용한 창 %s개"
                  % (r["model"], r["seed"], tag, NAMES[int(r["pred"])], float(r["max_prob"]), r["used"]))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])

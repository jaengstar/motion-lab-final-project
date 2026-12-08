#!/bin/bash
# 영상 한 편을 넣어 좌표 추출 -> 예측 -> 시각화 영상까지 만든다.
# 사용법: bash examples/classify_video.sh <영상 파일> [결과 폴더 이름]
# 결과:   results/restricted/<결과 폴더 이름>/ 아래 coords, pred, visual
set -e
if [ -z "$1" ]; then
  echo "사용법: bash examples/classify_video.sh <영상 파일> [결과 폴더 이름]"
  exit 1
fi
VIDEO="$1"
NAME="${2:-my_video}"
O="results/restricted/$NAME"
PY=.venv/bin/python

$PY -m abd.evaluate extract --set probe --videos "$VIDEO" --orientation upright --out "$O/coords"
$PY -m abd.evaluate infer --coords "$O/coords" --out "$O/pred"
$PY -m abd.evaluate visualize --set probe --video "$VIDEO" --coords "$O/coords" \
    --pred "$O/pred/predictions_video.csv" --out "$O/visual"
$PY examples/show_prediction.py "$O/pred/predictions_video.csv"
echo "시각화 영상: $O/visual"

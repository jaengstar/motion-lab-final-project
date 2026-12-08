# 평가·시각화 실행기 사용법 (F06-E)

녹화된 영상 파일을 사후에 분석하는 프로그램이다. 실시간 시스템이 아니다. 학습·모델 선택은 하지 않는다.

## 1. 처리 순서

1. **추출 (영상당 한 번)**: OpenCV 4.11.0 FFMPEG 1스레드 디코딩 → 회전 메타데이터 처리 → 15 Hz PTS 격자(tick마다 격자에 가장 가까운 프레임, 정확히 중간인 프레임은 쓰지 않음) → MediaPipe Pose 0.10.21 Heavy(`model_complexity=2`, `smooth_landmarks=True`, 검출·추적 신뢰도 0.5/0.5, 그래프 시각 = 프레임 PTS μs) → World 좌표 (x, −y, z) m. 개발 좌표를 만든 `motion-lab-v4.0/fp04/scripts/extract.py`와 배포 판독기 `motion.py`의 계산을 그대로 옮겼다. 보간·프레임 합성 없음.
2. **추론 (동결 모델 12개)**: 같은 좌표 파일을 K1·R·G·H × 시드 42·123·2026에 넣는다. 체크포인트는 `docs/F06_FINAL_MODEL_INVENTORY.csv`의 SHA-256·학습 설정과 같을 때만 연다. CPU 1스레드, 결정적 연산.
3. **창**: 검출된 tick이 30개 연속인 구간에서 30프레임 창, 15 tick 간격. 창별 Softmax의 평균(영상 단위) → 최댓값 클래스.
4. **무효 입력** (`F02_FEATURE_SPEC.md` 4절): raw 비유한값 → 모든 모델에서 그 창 제외. 기하 무효 프레임(몸통축·관절 벡터 길이 ≤ 1e-6 m) → G·H만 그 창 제외, 건수 기록. 유효 창이 0개 → 그 모델은 무예측(분모에 남김). 가시성이 낮다는 이유로 예측을 지우지 않는다.
5. **집계** (`abd/report.py`): 30편 / 기립 24편 / 착석 Press 6편(정답 수·재현율·오분류 방향, Macro-F1 없음) / 방향별 10편 / 장소별 15편 / 장소×방향 5편 / 클래스별, 모델×시드별과 3시드 요약. 3시드 판정 90건은 독립 영상 90편이 아니다.

## 2. 명령

```bash
# 개발 영상 점검 (개발 원장의 영상만)
.venv/bin/python -m abd.evaluate extract --set dev --ids <개발ID> ... --out results/restricted/<폴더>/coords
.venv/bin/python -m abd.evaluate infer --coords results/restricted/<폴더>/coords --out results/restricted/<폴더>/pred
.venv/bin/python -m abd.evaluate visualize --set dev --video <개발영상경로> --coords <좌표폴더> [--pred <predictions_video.csv>] --out results/restricted/<폴더>/visual

# 기술 시험 영상 (휴대폰 원본 등, 평가 영상 아님)
.venv/bin/python -m abd.evaluate extract --set probe --videos <파일> --orientation upright --out results/restricted/<폴더>/coords

# 봉인 (파일 수준 점검만): sealed_test/videos/ 의 30편 + 작성한 촬영 기록
.venv/bin/python tools/f07_seal.py --shooting <작성한 SHOOTING_MANIFEST.csv>

# F07 공식 평가 (승인 기록이 있을 때만): 새 폴더에 30편 추출 1회 → 12모델 → 360건 → 집계
.venv/bin/python -m abd.evaluate official --out results/restricted/F07/official
.venv/bin/python -m abd.evaluate visualize --set sealed --video ABD30_T05_HOME_PT_F \
    --coords results/restricted/F07/official/coords --pred results/restricted/F07/official/pred/predictions_video.csv \
    --out results/restricted/F07/visual
```

## 3. 자료 경로 분리와 완전성

| 집합 | 읽는 곳 | 제한 |
|---|---|---|
| dev | FP-02 원본 폴더의 `F####.mp4` | `data/development.csv`에 있는 id만 |
| probe | 지정한 파일 | `sealed_test`·`locked`·`holdout` 경로와 `ABD30_*` 이름 거부 |
| sealed | `sealed_test/videos/` | `official`과 `visualize --set sealed`에서만. `config/F07_APPROVAL.json`(approved, stage F07)이 가리키는 기술 동결 목록의 해시·전체 항목 일치, 그 목록이 대체하지 않은 F06 동결 항목 전체 일치, 승인된 SEALED_MANIFEST·SHOOTING_MANIFEST 해시 일치. 이 검사 전에는 봉인 파일 목록도 읽지 않는다. 영상마다 읽기 전에 SHA-256 대조 |

- `official`: 출력 폴더는 새 폴더여야 하고(이전 실행 산출물 혼합 방지), 실행 중 `.running.lock`으로 다른 프로세스를 막는다. 촬영 계획(`docs/SHOOTING_MANIFEST_TEMPLATE.csv`) = SEALED_MANIFEST = 촬영 기록(장소·조건·방향)을 추출 전에 대조한다. 결과는 영상 30 × K1·R·G·H × 시드 3 = 360행이 중복·누락·외부 행 없이 있어야 한다. 좌표 파일은 각 영상의 해시와 추출 기록 해시로 대응을 확인한다. 추출 오류가 나면 산출물을 지우지 않고 기록한 뒤 멈춘다(재실행하지 않음).
- `visualize --set sealed`: 승인된 목록의 한 편만, 공식 좌표 파일(영상 해시 대조)과 공식 예측표(`--pred`)를 써서 그린다. 시각화의 판정·확률이 공식 행과 다르면 멈춘다.
- 유효 창이 없는 영상도 판정 행(무예측)을 남긴다. 창이 하나도 없어도 표 머리글은 그대로 쓴다.
- 비유한 World 좌표가 나와도 추출을 멈추지 않고 기록한다(보간·대체·영상 제외 없음). 그 프레임이 든 창은 모든 모델에서 무효, 기하 특징만 무효인 창은 G·H에서 제외(`F02_FEATURE_SPEC.md` 4절). 2D 좌표·가시성의 비유한값은 그리지 않고 품질 기록에서 따로 센다.

## 4. 출력

| 파일 | 내용 |
|---|---|
| `<영상>.npz` | sampled tick·PTS, 검출 tick, raw(N×99), 가시성(N×33), 정규화 이미지 좌표(N×33×2), 창 시작 tick |
| `<영상>.json`, `extraction_log.csv` | 파일 크기·SHA-256, 회전 메타데이터·적용 여부, 디코딩 프레임 수, 컨테이너 fps, 해상도, 길이, 최대·최소 간격 |
| `predictions_video.csv` | 영상×모델×시드: 판정, 평균 확률, 사용/제외/전체 창, 무예측 사유, 평균 확률 최댓값, 영상 판정과 같은 창 비율 |
| `predictions_window.csv` | 창별 확률, 제외 사유 |
| `quality.csv` | 검출 프레임 비율, 12관절(어깨·팔꿈치·손목·골반·무릎·발목) 평균 가시성, 12관절이 화면 안에 있는 비율, 창 수, 비유한 World·2D·가시성 프레임 수 |
| `EVAL_*.csv` | 집계 표: 모델×시드 단위별, 3시드 요약, 착석 Press(정답 수·재현율·오분류 방향), 모델 쌍 불일치·대응 정오답 2×2, 영상별, 4×5 혼동행렬, 클래스별 Precision·Recall·F1·영상 수, 공식 R-S42 독립 재계산 |
| `official_run.json` | 승인 기록, 코드 해시, 영상·좌표 해시, 완전성 결과, 예측표 해시, 상태(running / extraction_error / complete) |
| 시각화 `*.mp4`, `*_ticks.csv` | 2D 골격, 관절각·손목 상대 높이(보조 표시, R의 입력 아님), 현재 창 4클래스 Softmax, 영상 판정, 입력 품질, 창 타임라인 |

가시성·Softmax는 좌표 정확도나 보정된 확률이 아니다. 품질 값은 판정을 바꾸지 않는다.

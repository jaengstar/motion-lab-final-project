# MOTION LAB · 3D 관절 좌표로 네 가지 운동 분류하기

운동 영상 한 편을 넣으면 **Squat, Bicep Curl, Shoulder Press, Overhead Triceps Extension** 가운데 하나를 답한다.

1. MediaPipe Pose로 영상에서 3D 관절 좌표(관절 33개 × x, y, z = 99개 숫자)를 1초에 15번 뽑는다.
2. 30프레임(2초)을 한 묶음(창)으로 만든다. 창은 15프레임(1초)씩 옮겨 가며 만든다.
3. 창마다 MLP(다층 퍼셉트론)가 네 운동의 Softmax 값을 낸다.
4. 한 영상의 모든 창의 Softmax를 평균해서 가장 큰 운동을 그 영상의 답으로 한다. 창마다 낸 답을 세는 다수결이 아니다. 그래서 틀린 창이 있어도 나머지 창의 점수가 크면 영상의 답은 맞을 수 있다.

2초는 운동 한 번(반복 1회)의 길이와 맞춘 것이 아니다. 창 하나에 반복 한 번이 다 들어 있다는 보장은 없다.

- 최종 모델: **R** (좌표 99개 × 30프레임 = 2,970개 입력 → 128 → 64 → 4, 파라미터 388,804개), 학습 시드 42
- 과목: 인공지능과 머신러닝 Final Project
- 저장소: https://github.com/jaengstar/motion-lab-final-project
- 녹화된 영상을 나중에 분석하는 프로그램이다. 실시간 프로그램이 아니다.

## 1. 환경과 설치

| 항목 | 확인한 값 |
|---|---|
| Python | 3.9 (3.9.23에서 확인) |
| 운영체제 | macOS, Intel CPU |
| GPU | 쓰지 않는다 (CPU 1스레드) |

```bash
python3.9 -m venv .venv
SYSTEM_VERSION_COMPAT=0 .venv/bin/pip install --only-binary=:all: -r requirements.txt
```

`SYSTEM_VERSION_COMPAT=0`은 macOS에서만 필요하다. 일부 Python 3.9는 macOS 버전을 잘못 알려서 pip가 mediapipe 0.10.21을 찾지 못한다. 다른 운영체제에서는 `pip install -r requirements.txt`만 쓰면 된다(이 저장소는 macOS에서만 확인했다).

### MediaPipe Heavy 모델 받기

영상에서 좌표를 뽑으려면 MediaPipe Pose의 Heavy 모델 파일(`pose_landmark_heavy.tflite`)이 필요하다. pip 설치에는 들어 있지 않고 이 저장소에도 넣지 않았다. 아래 명령을 한 번 실행하면 MediaPipe가 자기 공식 주소(`storage.googleapis.com/mediapipe-assets/`)에서 받는다. 학습만 할 때는 필요 없다.

```bash
.venv/bin/python -m abd.video --fetch-heavy
```

```bash
.venv/bin/python -m abd.video --check-heavy
```

- 첫 명령은 파일을 받고 SHA-256 해시를 확인한다. 둘째 명령은 해시만 확인한다(다르면 종료 코드 1).
- 기대하는 해시: `59e42d71bcd44cbdbabc419f0ff76686595fd265419566bd4009ef703ea8e1fe`

## 2. 전체 실행 순서

수업 스크립트의 순서(p1_2 → p2 → p3 → p4)와 이 저장소의 명령은 이렇게 대응한다.

| 수업 스크립트 | 하는 일 | 이 저장소 |
|---|---|---|
| p1, p1_2 | 영상에서 관절 좌표를 뽑고 후처리한다 | `python -m abd.evaluate extract` (`abd/video.py`). 높이 보정 후처리(p1_2)는 비교 모델 K1의 입력에만 쓴다(`abd/features.py`의 `e02`). 학습용 468편은 이미 뽑아 둔 좌표 `data/dev/*.npz`를 쓴다 |
| p2 | 30프레임 창으로 데이터셋을 만든다 | 따로 파일을 만들지 않는다. 학습과 추론 때 `abd/data.py`, `abd/video.py`가 좌표에서 바로 창을 만든다 |
| p3 | 모델을 학습한다 | `python -m abd.final R 42` (최종 모델), `python -m abd.run R,1,42` (교차검증 한 번) |
| p4 | 예측하고 결과를 본다 | `python -m abd.evaluate infer`, `python -m abd.evaluate visualize` |

처음부터 끝까지 한 번 실행하는 순서:

```bash
# 1) 설치 (1절)
# 2) 학습: 개발 468편으로 최종 모델을 다시 학습해 본다 (약 30초)
.venv/bin/python -m abd.final R 42 --out repro_check/models
# 3) 새 영상 한 편을 분류하고 시각화한다 (Heavy 모델 필요)
bash examples/classify_video.sh <영상 파일> my_video
# 4) 시험
.venv/bin/python -m unittest discover -s tests -v
```

## 3. 학습

```bash
.venv/bin/python -m abd.final R 42 --out repro_check/models
```

- `data/development.csv`(영상 목록과 라벨)와 `data/dev/<id>.npz`(영상별 관절 좌표) 468개, 창 12,026개를 모두 써서 5 Epoch 학습한다.
- 결과: `R-S42.pt`(모델), `R-S42.json`(학습 기록), `R-S42_history.csv`(Epoch별 손실), `R-S42_devpred.npz`(학습 자료에 대한 예측, 재현 확인용).
- `--out`을 빼면 `models/final/`에 쓴다. 같은 이름의 모델이 이미 있으면 덮어쓰지 않고 멈춘다. 저장소에 든 모델을 지키려고 위 명령은 다른 폴더에 쓴다.
- 다른 모델과 시드: `K1`, `R`, `G`, `H` × `42`, `123`, `2026`. 저장소의 `models/final/`에 12개가 모두 들어 있다.

교차검증(모델을 고를 때 쓴 실험) 한 번은 이렇게 실행한다. 결과는 `runs/R-F1-S42/`에 생긴다.

```bash
.venv/bin/python -m abd.run R,1,42
```

보고서의 개발 결과는 이 실행을 모델 5개 × fold 4개 × 시드 3개 = 60번 한 것이다. 그 가운데 K1·R 24번은 이전 실험의 결과를 새 코드로 다시 낸 것이고, G·H·C 36번이 이번에 새로 한 비교다(`docs/CORRECTIONS.md` 2.1). 집계한 표는 `results/F04/`, `results/F05/`에 있다.

## 4. 새 영상으로 실행하기 (데모 실행)

MOV나 MP4 영상 한 편이면 된다. 한 사람이 화면 안에 온몸이 나오게 찍힌 영상을 권한다.

```bash
bash examples/classify_video.sh <영상 파일> my_video
```

이 스크립트는 아래 세 명령을 차례로 실행하고 예측을 출력한다. 결과는 `results/restricted/my_video/` 아래에 생긴다(결과 폴더는 `results/restricted/` 아래에만 만들 수 있다).

```bash
O=results/restricted/my_video
.venv/bin/python -m abd.evaluate extract --set probe --videos <영상 파일> --orientation upright --out $O/coords
.venv/bin/python -m abd.evaluate infer --coords $O/coords --out $O/pred
.venv/bin/python -m abd.evaluate visualize --set probe --video <영상 파일> --coords $O/coords --pred $O/pred/predictions_video.csv --out $O/visual
```

| 명령 | 하는 일 | 결과 파일 |
|---|---|---|
| `extract` | 1초에 15장을 골라 MediaPipe로 3D 좌표를 뽑는다 | `coords/<영상 이름>.npz`, `.json` |
| `infer` | 모델 12개(K1·R·G·H × 시드 3개)로 예측한다 | `pred/predictions_video.csv`(영상별), `predictions_window.csv`(창별) |
| `visualize` | 영상 위에 골격을 그리고, 옆에 영상 전체 예측, 지금 창의 Softmax, 창 타임라인을 보여 주는 MP4를 만든다 | `visual/<영상 이름>_R-S42.mp4`, `_ticks.csv` |

- `--orientation upright`: 휴대폰 세로 영상처럼 회전 정보가 있는 영상을 화면에 보이는 방향으로 돌려서 읽는다. 회전 정보가 없는 영상에는 아무 일도 하지 않는다.
- `extract`는 같은 폴더에 같은 영상을 두 번 뽑지 않는다. 다시 하려면 결과 폴더 이름을 바꾼다.
- 영상의 프레임 수가 파일에 적힌 값과 다르면 멈춘다. 이때는 `--frame-count warn`을 붙이면 경고만 남기고 계속한다.
- `predictions_video.csv`의 `pred`는 0 Squat, 1 Bicep Curl, 2 Shoulder Press, 3 Overhead Triceps Extension이다. `examples/show_prediction.py`가 이름으로 바꿔 보여 준다.
- **정답 라벨을 넣지 않으므로, 새 영상에서는 맞았는지 틀렸는지를 표시하지 않는다.** 화면에는 모델의 예측만 나온다.
- 화면의 관절각과 손목 높이는 보조 표시다. 최종 모델 R의 입력이 아니다(R은 좌표 99개만 쓴다).
- Softmax 값은 모델이 낸 점수다. 그 값만큼 정답일 확률이라는 뜻은 아니다.
- 시각화 MP4는 OpenCV의 `mp4v` 코덱으로 저장된다(H.264가 아니다). 화면 글꼴은 macOS의 기본 한글 글꼴을 쓴다.
- 평가에 쓴 직접 촬영 영상의 파일 이름(`ABD30_`으로 시작)은 이 경로에서 거부한다.

### 제출한 데모 영상을 만든 방법

E-class에 낸 데모 영상은 위 명령으로 만든 것이 아니라, **공식 평가 때 저장한 결과를 다시 그린 것**이다.

- 직접 촬영 30편의 공식 평가(5절)에서 저장한 좌표와 예측 표를 읽어서, 별도 도구 `tools/f09_demo.py`가 화면을 그렸다. 좌표 추출과 추론을 다시 실행하지 않았다.
- 정답 라벨이 있는 영상이라 창마다 정답/오답을 표시했다. 얼굴과 배경은 완성된 화면에서만 가렸다(모델 입력은 그대로다).
- 장면 구성은 `config/F09_DEMO_PLAN.json`에 있다: 네 운동의 정상 예측 4장면, 최종 모델이 2초 창을 틀린 장면 1개, 비교 모델이 영상 전체를 틀린 장면 1개.
- 이 도구는 저장소에 없는 자료(직접 촬영 영상, 그 좌표와 영상별 예측 표)가 있어야 실행된다. 그래서 다른 컴퓨터에서는 실행되지 않는다. 만든 방법을 보이려고 코드만 넣었다.
- 데모 영상과 원본 영상은 저장소에 올리지 않는다.

## 5. 결과 요약

평가가 세 가지다. 서로 성격이 달라서 숫자를 합치지 않는다.

| 평가 | 자료 | 쓰임 |
|---|---|---|
| 개발 평가 | 공개 데이터 468편 (그룹 4-fold 교차검증) | 모델을 고르는 데 썼다. 내부검증은 Epoch를 고르는 데, OOF 예측은 미리 정한 선정 규칙을 적용하는 데 썼다. 최종 성능이 아니다 |
| 공식 평가 | 직접 촬영 30편 | 최종 성능. 모델과 규칙을 고정한 뒤 한 번만 실행했다 |
| 외부 후속 평가 | MM-Fit 공개 영상에서 고른 12편 | 공식 평가 결과를 본 뒤에 설계한 탐색 평가다 |

### 5.1 개발 평가 (공개 데이터 468편)

OOF(out-of-fold) 예측은 그 영상의 그룹을 학습에 쓰지 않은 모델이 낸 예측이다. 숫자는 시드 3개의 평균 ± 표준편차다.

| 모델 | 입력 | 파라미터 | Macro-F1 | 정확도 |
|---|---|---:|---|---:|
| K1 | 높이 보정 좌표 99 (수업 베이스라인) | 388,804 | 0.920 ± 0.015 | 92.1% |
| **R** | 좌표 99 | 388,804 | 0.929 ± 0.021 | 92.9% |
| G | 기하 특징 10 (관절각 8, 손목 높이 2) | 47,044 | 0.921 ± 0.015 | 92.1% |
| H | 좌표 99 + 기하 특징 10 | 427,204 | 0.935 ± 0.006 | 93.6% |
| C | 좌표 99, 크기를 H에 가깝게 키움 | 428,259 | 0.932 ± 0.007 | 93.2% |

- 모델 사이의 차이가 시드에 따른 차이보다 작다. 학습 전에 정한 규칙(새 입력이 기준만큼 분명히 낫지 않으면 단순한 R을 쓴다)에 따라 R을 골랐다. R이 가장 좋다는 뜻이 아니다. 규칙과 적용 과정은 `docs/F02_SELECTION_PROTOCOL.md`, `docs/SELECTION.md`에 있다.
- C는 개발 단계의 비교용이다. 최종 학습과 그 뒤 평가에는 쓰지 않았다.
- 대표 시드 42와 최종 Epoch(5)는 개발 결과가 나온 뒤, 공식 평가 전에 정했다. 시드 42는 OOF 점수로 고르지 않았다(R의 세 시드 가운데 가장 낮은 0.912). 정한 순서는 `docs/CORRECTIONS.md` 2.2에 있다.
- Fold 1·3·4는 같은 내부검증 70편을 쓰고, Fold 2의 내부검증은 대부분의 학습에서 Macro-F1 1.000에 닿았다. 데이터 누수는 아니지만 Epoch 선택에 영향을 줄 수 있는 한계다(`docs/CORRECTIONS.md` 2.3).
- 측면 영상은 모든 모델에서 정면보다 낮았다. 앉아서 한 Shoulder Press는 R의 OOF 예측에서 많이 틀렸다(`results/F05/F05_VIEW_SUMMARY.csv`, `F05_SEATED_PRESS.csv`).

### 5.2 공식 평가 (직접 촬영 30편)

학습과 모델 선택에 쓰지 않은 영상이다. 모델 12개와 평가 규칙을 먼저 고정하고, 영상 30편의 해시를 기록한 뒤 한 번만 평가했다. 결과를 본 뒤에 모델, 규칙, 영상을 바꾸지 않았다.

| 최종 모델 R 시드 42 | 결과 |
|---|---|
| 영상 | 30편 가운데 30편 정답 (정확도 100%, Macro-F1 1.000) |
| 2초 창 | 988개 가운데 985개 정답 |
| 예측이 없는 영상 | 0편 |

- 같은 30편에서 비교 모델의 정답 수(시드 42 / 123 / 2026): K1 30 / 30 / 30, R 30 / 30 / 29, G 30 / 26 / 30, H 30 / 30 / 30.
- 모델 12개의 판정 360개 가운데 오답은 5개이고, 모두 Shoulder Press를 Squat으로 본 것이다.
- **읽을 때 주의할 점.** 한 사람이 하루에 집과 헬스장에서 한 번씩 길게 녹화한 뒤 운동 구간을 잘라 만든 클립 30개다. 서로 독립인 30번의 촬영이 아니라 같은 사람을 반복해서 잰 것이다. 그래서 다른 사람, 다른 날, 다른 장소에서도 같은 성능이 나온다고 말할 수 없다. 30편으로는 입력 방식의 우열도 가릴 수 없다.

자세한 표: `results/F07/official/F07_TABLES.md`

### 5.3 외부 후속 평가 (MM-Fit 12편)

공식 평가 결과를 본 뒤에, 다른 사람이 찍힌 공개 영상에서도 되는지 보려고 추가로 했다. 미리 계획한 평가가 아니라 탐색 평가다. MM-Fit의 세션 3개에서 운동마다 한 구간씩 12편을 골랐다.

| 모델 | 정답 수 (시드 42 / 123 / 2026) |
|---|---|
| K1 | 12 / 12 / 12 |
| **R** | **12** / 12 / 12 (시드 42는 창 175개 가운데 175개 정답) |
| G | 11 / 10 / 11 (Macro-F1 평균 0.880). 틀린 판정 4개는 고유 클립 2편(두 세션의 Triceps Extension)에서 나왔다 |
| H | 12 / 12 / 12 |

- 12편뿐이고 세션 3개에 찍힌 사람이 몇 명인지 확인할 수 없다. 일반화 성능이라고 말하기 어렵다.
- MM-Fit의 영상, 라벨, 좌표는 이 저장소에 없다. 모델별 집계 표만 `results/F08/external/`에 있다. 출처와 이용 조건은 `DATA_SOURCES.md`에 적었다.

### 5.4 실패 사례

- **최종 모델이 2초 창을 틀린 영상.** 집에서 측면으로 찍은, 앉아서 한 Shoulder Press 한 편이다. 창 42개 가운데 3개를 Squat으로 봤다. 영상 전체로는 39개의 창이 맞아서 Shoulder Press로 맞혔다. 최종 모델이 30편에서 틀린 창 3개가 모두 이 영상에 있다.
- **비교 모델이 영상 전체를 틀린 경우.** 같은 영상을 R 시드 2026은 Squat으로 틀렸다(창 42개 가운데 16개만 정답). 시드 2026 모델은 시드뿐 아니라 학습 Epoch 수도 다르다(시드 42는 5 Epoch, 시드 2026은 8 Epoch).
- **기하 특징만 쓴 G.** 외부 평가에서 G는 한 세션의 Overhead Triceps Extension을 세 시드 모두 Shoulder Press로 봤다. 이 영상들에서 두 손목 사이의 거리는 두 운동이 크게 달랐는데(Triceps Extension은 어깨너비의 0.69~0.79배, Press는 1.87~1.93배), G의 입력 10개에는 이 값이 없다. 이것이 원인인지는 확인하지 않은 가설이다.
- 개발 평가에서는 측면 영상과 앉아서 한 Shoulder Press가 약했다.

## 6. 한계

- 테스트는 수행자 한 명이 하루에 찍은 영상이다. 새로운 사람들에게 얼마나 맞는지는 이 자료로 추정하기 어렵다.
- 한 컴퓨터(macOS, Intel CPU)에서만 확인했다. 다른 CPU나 운영체제에서는 소수점 아래 작은 차이가 날 수 있다.
- 운동이 아닌 동작이나 네 운동 밖의 운동을 넣어도 네 운동 가운데 하나로 답한다. "모름"이라는 답은 없다.
- 영상에 사람이 여러 명이면 MediaPipe가 고른 한 사람의 좌표만 쓴다.
- 교차검증 60번(`abd.run`)은 연구할 때 실행했고, 이 제출 저장소에서 다시 실행해 보지는 않았다. 제출 저장소에서는 최종 모델 R 시드 42 한 개만 다시 학습해 확인했다(7절).

## 7. 재현 확인

제출 전에 이 저장소를 **새 폴더에 복제하고 가상환경을 새로 만들어**, 이 README의 명령을 위에서부터 그대로 실행해 보았다 (2026-12-08, macOS, Intel CPU, Python 3.9.23).

| 확인한 것 | 명령 | 결과 |
|---|---|---|
| 설치 | 1절의 세 명령 | 오류 없이 끝남 |
| Heavy 모델 파일 | `--fetch-heavy`, `--check-heavy` | 받은 파일의 SHA-256이 1절의 값과 같음 |
| 시험 | `python -m unittest discover -s tests -v` | 14개 모두 통과 |
| 영상 한 편 실행 | `bash examples/classify_video.sh <영상> phone` | 좌표 추출 → 예측 → 시각화 MP4까지 만들어짐 |
| 최종 모델 재학습 (한 번) | 3절의 명령 | 저장소의 모델과 가중치가 완전히 같음 |

- **시험.** 저장소에 든 모델 R 시드 42로 개발 468편을 다시 예측해, 학습할 때 저장해 둔 예측과 비교한다. 468편의 판정이 모두 같고 확률 차이는 0.000001보다 작다. 완전히 같지 않은 까닭은 창을 한 번에 묶어 계산하는 방식이 학습 때와 달라서다(묶음이 다르면 컴퓨터의 덧셈 순서가 달라져 아주 작은 차이가 난다).
- **영상 한 편 실행.** 평가에 쓰지 않은 휴대폰 시험 영상(세로, 약 4초) 한 편으로 했다. 정답을 정해 두지 않은 영상이라 맞았는지는 따지지 않았고, 명령이 끝까지 실행되는지만 보았다. 뽑힌 좌표는 연구용 저장소에서 같은 영상으로 뽑았던 좌표와 완전히 같았다. 같은 폴더에 다시 추출하는 것과 평가 영상 이름(`ABD30_`)을 넣는 것은 설명대로 거부되었다.
- **재학습.** 무엇을 비교하고 어디까지 같아야 하는지를 실행 전에 적어 두고 한 번만 실행했다. 가중치 텐서 6개, Epoch별 손실 5개, 개발 자료 예측(창 12,026개, 영상 468편)이 저장소의 R 시드 42와 비트 단위로 같았다. 학습은 약 17초 걸렸다.
- **모델 파일 전체의 해시는 같지 않다.** `.pt` 파일에는 가중치와 함께 학습할 때의 `abd/` 폴더 전체 코드의 해시가 저장된다. 이 값이 두 가지 까닭으로 달라졌다. ① 공식 모델을 학습한 뒤에 평가, 추론, 영상 처리, 보고서, 시각화 코드 5개(`evaluate.py`, `infer.py`, `video.py`, `report.py`, `visualize.py`)가 `abd/`에 추가됐다. 학습에 쓰인 나머지 9개 파일은 바뀌지 않았다. ② 이 저장소는 거기에 더해 `abd/evaluate.py`의 한 줄(개발 영상 폴더의 경로)이 연구용 저장소와 다르다. ①만으로도 연구용 저장소에서 지금 다시 학습하면 코드 해시가 달라진다.
- 차이는 이 코드 해시와, PyTorch가 파일 내용에서 정하는 저장 번호(`serialization_id`) 두 곳뿐이다. 가중치·편향 6개, Epoch별 손실 5개, 개발 창 예측 12,026개와 영상 예측 468개가 같고, 개발 예측 파일(`R-S42_devpred.npz`)은 바이트까지 같다. 저장소의 모델에서 코드 해시만 새 값으로 바꿔 저장하면 재학습한 파일과 바이트 단위로 같아지는 것도 확인했다.
- 재학습으로 만든 모델은 확인에만 썼다. 최종 모델은 처음부터 저장소에 든 `models/final/R-S42.pt`다.
- 재학습은 이 절을 적기 전의 첫 커밋에서 했다. 그 뒤에 바뀐 파일은 `README.md`와 `tests/test_submission.py`(출력 문구)뿐이고, 코드(`abd/`), 설정, 자료, 모델은 바뀌지 않았다. 설치, 시험, 영상 한 편 실행은 README를 고친 뒤의 커밋에서도 다시 확인했다.
- **GitHub 공개 저장소에서 다시 확인.** 공개한 뒤(2026-12-09) 같은 컴퓨터에서 로그인하지 않고 `git clone https://github.com/jaengstar/motion-lab-final-project.git`으로 새 폴더에 내려받아, 새 가상환경에서 설치, Heavy 모델 받기와 해시 확인, 시험 14개, 영상 한 편 실행(같은 폴더에 다시 추출하기와 평가 영상 이름의 거부 포함)을 다시 했다. 결과는 위와 같았고, 내려받은 파일 614개의 SHA-256이 모두 이 저장소의 것과 같았다. 이 확인은 커밋 `2a8ecba`에서 했다. 그 뒤의 커밋은 이 README의 문구만 바꿨다. 재학습은 공개 저장소에서 다시 하지 않았다.
- 확인하지 않은 것: 다른 컴퓨터와 다른 운영체제(Windows, Linux), GPU, 교차검증 60번 전체의 재실행.

### 7.1 이 저장소만으로 다시 할 수 있는 것과 없는 것

| 할 수 있다 | 방법 |
|---|---|
| 공개된 개발 자료로 모델 학습 재현 | 3절 (`data/dev`의 468편 좌표와 라벨) |
| 새 영상의 좌표 추출, 예측, 시각화 | 4절 |
| 공식 평가와 외부 평가의 결과 확인 | 집계 표 (`results/F07/official/`, `results/F08/external/`) |

| 할 수 없다 | 까닭 |
|---|---|
| 공식 평가 30편을 처음부터 다시 계산 | 직접 촬영 영상과 그 좌표는 개인의 몸 움직임 자료라 공개하지 않았다 |
| 외부 평가 12편을 처음부터 다시 계산 | MM-Fit 라벨 묶음의 이용 조건이 분명하지 않고, 참가자별 좌표도 공개하지 않았다 |

## 8. 폴더 구성

| 경로 | 내용 |
|---|---|
| `abd/` | 특징 계산, 모델, 학습, 추론, 평가 실행기, 시각화 |
| `config/` | 실험 설정, 최종 Epoch, 데모 장면 구성 |
| `data/development.csv` | 개발 468편의 목록과 라벨 (0 Squat, 1 Bicep Curl, 2 Shoulder Press, 3 Triceps Extension) |
| `data/dev/*.npz` | 개발 468편의 관절 좌표 (키포인트) |
| `models/final/` | 학습된 모델 12개와 학습 기록 |
| `results/` | 집계 결과 표 (영상별 행은 없다) |
| `docs/` | 학습 전에 적어 둔 계획과 규칙, 모델 선정 기록, 모델 목록, 정정 문서(`CORRECTIONS.md`) |
| `licenses/` | MediaPipe의 Apache License 2.0 전문 |
| `eval/README_EVAL.md` | 평가 실행기 설명 |
| `examples/` | 새 영상을 분류하는 예제 |
| `tests/` | 이 저장소만으로 실행되는 시험 |
| `tools/` | 제출용 데모를 만든 도구 (4절) |

넣지 않은 것: 원본 영상, 데모 영상, 직접 촬영 30편의 좌표와 영상별 예측 표, MM-Fit의 영상·라벨·좌표, MediaPipe Heavy 모델 파일, 보고서 파일.

`docs/`의 문서는 연구할 때 쓴 것을 그대로 옮겼다. 학습 전에 쓴 `F02_*.md`는 고치지 않았고, 틀린 표현과 빠진 설명은 **`docs/CORRECTIONS.md`**에 모았다(원문과 다르면 이 문서가 맞다). 문서에 나오는 커밋 번호, 다른 문서 이름, `official` 같은 일부 명령은 공개하지 않은 연구용 저장소의 것이라 이 저장소에서는 찾을 수 없거나 실행되지 않는다. 그 목록도 `docs/CORRECTIONS.md` 3절에 있다.

## 9. 데이터 출처, 라이선스, 인용

- 학습 자료: Duddela Sai Prashanth 외 (2026). *A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels*. Mendeley Data, V3. doi:10.17632/kgbb3yn47p.3. CC BY 4.0.
- 외부 평가 자료: Strömbäck 외 (2020). *MM-Fit: Multimodal Deep Learning for Automatic Exercise Logging across Sensing Devices*. doi:10.1145/3432701. RGB 영상 배포본 doi:10.5281/zenodo.7672767, CC BY 4.0. 이 저장소에는 넣지 않았다.
- MediaPipe: Apache License 2.0. `abd/visualize.py`의 골격 연결선 목록은 MediaPipe의 `POSE_CONNECTIONS`를 옮겨 적은 것이라, 라이선스 전문을 `licenses/MEDIAPIPE_LICENSE.txt`에 넣었다.
- 외부 평가 자료 MM-Fit에서 CC BY 4.0이 분명한 것은 RGB 영상 배포본이다. 공식 홈페이지의 라벨 묶음은 이용 조건을 글로 찾지 못했다. 그래서 라벨과 참가자별 좌표는 넣지 않고, 모델별 집계 결과와 방법만 적었다.
- 이 저장소의 코드에는 오픈소스 라이선스를 붙이지 않았다.

자세한 내용은 `DATA_SOURCES.md`와 `THIRD_PARTY_NOTICES.md`에 있다.

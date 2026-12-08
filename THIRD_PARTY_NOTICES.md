# 다른 사람이 만든 것에 대한 표기

이 저장소가 쓰는 데이터, 모델 파일, 라이브러리의 출처와 라이선스다. 데이터의 자세한 내용은 `DATA_SOURCES.md`에 있다.

## 1. 데이터

| 자료 | 라이선스 | 이 저장소에 |
|---|---|---|
| A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels (Mendeley Data, V3, doi:10.17632/kgbb3yn47p.3) | CC BY 4.0 | 영상에서 뽑은 관절 좌표와 운동 라벨이 들어 있다 (`data/`). 영상은 없다 |
| MM-Fit RGB 영상 (Zenodo, doi:10.5281/zenodo.7672767; 논문 doi:10.1145/3432701) | CC BY 4.0 | 들어 있지 않다. 모델별 집계 결과만 있다 |
| MM-Fit 라벨 묶음 (공식 홈페이지 배포) | 글로 적힌 조건을 찾지 못함 | 들어 있지 않다 |

CC BY 4.0 전문: https://creativecommons.org/licenses/by/4.0/

## 2. MediaPipe

| 대상 | 라이선스 | 이 저장소에 |
|---|---|---|
| MediaPipe 0.10.21 (Google) | Apache License 2.0 | 들어 있지 않다. `requirements.txt`로 설치한다 |
| Pose Heavy 모델 파일 `pose_landmark_heavy.tflite` | 모델 카드에는 Apache 2.0으로 적혀 있다. 파일 자체의 재배포 조건은 따로 확인하지 못했다 | **들어 있지 않다.** `python -m abd.video --fetch-heavy`를 실행하면 MediaPipe가 공식 주소에서 받는다 |

`abd/visualize.py`의 골격 연결선 목록(관절 번호 쌍 35개)은 MediaPipe의 `mediapipe/python/solutions/pose_connections.py`에 있는 `POSE_CONNECTIONS`를 옮겨 적은 것이다.

- 원본의 표기: Copyright 2021 The MediaPipe Authors. Licensed under the Apache License, Version 2.0.
- 옮기면서 바꾼 것: 파이썬 `frozenset`을 튜플 목록으로 적었다. 연결선 자체는 같다.
- Apache License 2.0 전문: `licenses/MEDIAPIPE_LICENSE.txt` (MediaPipe 0.10.21 배포본에 들어 있는 라이선스 파일을 그대로 복사했다)

## 3. 라이브러리

모두 `requirements.txt`로 설치만 하고, 저장소에 사본을 넣지 않았다.

| 라이브러리 | 버전 | 라이선스 |
|---|---|---|
| PyTorch | 2.2.2 | BSD 3-Clause |
| NumPy | 1.26.4 | BSD 3-Clause |
| OpenCV (opencv-contrib-python) | 4.11.0.86 | Apache License 2.0 |
| MediaPipe | 0.10.21 | Apache License 2.0 |
| protobuf | 4.25.9 | BSD 3-Clause |
| JAX, jaxlib | 0.4.30 | Apache License 2.0 |
| Matplotlib | 3.9.4 | Matplotlib License (PSF 계열) |
| SciPy | 1.13.1 | BSD 3-Clause |
| Pillow | 11.3.0 | MIT-CMU (HPND) |

## 4. 수업 자료

모델 구조(입력을 펼쳐서 128 → 64 → 4로 가는 MLP)와 높이 보정 후처리(K1의 입력)는 수업에서 받은 베이스라인 코드의 방식을 따랐다. 수업 코드 파일은 이 저장소에 넣지 않았다.

## 5. 이 저장소의 코드

이 저장소의 코드는 과제 제출과 채점을 위해 공개한다. 별도의 오픈소스 라이선스는 붙이지 않았다. 붙일지는 작성자가 정한다.

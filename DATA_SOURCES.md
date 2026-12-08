# 데이터 출처와 이용 조건

이 프로젝트가 쓴 자료는 세 가지다. 학습용 공개 데이터, 직접 촬영한 테스트 영상, 외부 후속 평가에 쓴 공개 데이터(MM-Fit)다. 자료마다 저장소에 넣은 것과 넣지 않은 것을 적었다.

## 1. 학습(개발) 자료: Mendeley Data의 운동 영상 데이터셋

| 항목 | 내용 |
|---|---|
| 이름 | A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels |
| 만든 사람 | Duddela Sai Prashanth, Priya Kamath, Rakshith Bhandary, S Ashlesh Pai, Pratham PN, Advith P, Abhishek Mashetty |
| 배포 | Mendeley Data, V3 (2026) |
| DOI | 10.17632/kgbb3yn47p.3 |
| 라이선스 | CC BY 4.0 (출처를 밝히고 바꾼 점을 적으면 가공한 자료를 배포할 수 있다) |

### 바꾼 점

1. 일곱 운동 1,042편 가운데 네 운동(Squat, Bicep Curl, Shoulder Press, Overhead Triceps Extension) 604편만 골랐다.
2. 41편을 뺐다: 내용이 완전히 같은 사본 17편, 같은 영상에 운동 이름이 서로 다르게 붙은 11편, 판정을 미룬 13편. 남은 563편은 파일 해시가 모두 다르다.
3. 같은 파일을 하나라도 함께 가진 수행자 코드를 한 그룹으로 묶었다(21그룹). 그룹은 학습과 평가에 같은 영상이 겹치지 않게 하려는 단위다. 실제 사람 수를 뜻하지 않는다.
4. 563편 가운데 17그룹 468편을 이 프로젝트의 학습과 교차검증에 썼다. 나머지 4그룹 95편은 이전 실험에서 평가에 이미 쓴 자료라 이번에는 쓰지 않았다.
5. 영상에서 MediaPipe Pose(Heavy)로 3D 관절 좌표를 1초에 15번 뽑았다. 영상은 저장소에 넣지 않고 좌표만 넣었다.
6. 영상 파일 이름과 수행자 코드를 새 번호(`F0096`, `G_003` 같은 모양)로 바꿨다. 원래 파일 이름과 수행자 코드는 저장소에 없다.
7. 원본의 자세 좋음/나쁨 라벨은 쓰지 않았다. 운동 종류 라벨만 썼다.

### 저장소에 넣은 것

| 파일 | 내용 |
|---|---|
| `data/development.csv` | 468편의 목록. 열: `id`(새 번호), `group`(그룹 번호), `y`(라벨: 0 Squat, 1 Bicep Curl, 2 Shoulder Press, 3 Overhead Triceps Extension), `view`(촬영 방향), `pilot`, `n`(창 개수), `g1`~`g4`(fold별 역할: train, val, oof), `v1`~`v4`(이전 실험의 분할, 지금은 쓰지 않음), `cache`(좌표 파일의 SHA-256) |
| `data/dev/<id>.npz` | 영상 한 편의 좌표. `raw`: (검출된 프레임 수, 99) 크기의 3D 좌표(m 단위, 관절 33개 × x, y, z). `ids`: 각 행이 몇 번째 프레임(15 Hz)인지. `starts`: 30프레임 창이 시작하는 프레임 번호 |

원본 영상은 넣지 않았다. 원본이 필요하면 위 DOI에서 받을 수 있다.

## 2. 테스트 자료: 직접 촬영한 30편

| 항목 | 내용 |
|---|---|
| 만든 사람 | 작성자 본인 (수행자 1명) |
| 구성 | 네 운동, 정면·대각·측면, 집과 헬스장. Shoulder Press는 서서 한 것과 앉아서 한 것을 따로 찍었다. 계획표는 `docs/SHOOTING_MANIFEST_TEMPLATE.csv` |
| 저장소에 넣은 것 | 집계 결과 표만 (`results/F07/official/`). 영상별 행은 없다 |
| 넣지 않은 것 | 원본 영상, 영상별 좌표, 영상별·창별 예측 표 |

과제 안내는 키포인트와 라벨을 저장소에 올리라고 한다. 이 저장소에는 **학습 자료의 키포인트와 라벨**이 들어 있다. 테스트 30편의 키포인트는 작성자 본인의 몸 움직임 좌표라서 넣지 않았다.

## 3. 외부 후속 평가 자료: MM-Fit

| 항목 | 내용 |
|---|---|
| 논문 | Strömbäck, D., Huang, S., Radu, V. (2020). MM-Fit: Multimodal Deep Learning for Automatic Exercise Logging across Sensing Devices. *Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies*, 4(4). doi:10.1145/3432701 |
| RGB 영상 배포본 | Zenodo, doi:10.5281/zenodo.7672767. 라이선스 CC BY 4.0. 세션별 RGB 영상 파일 21개가 들어 있다 |
| 라벨 묶음 | MM-Fit 공식 홈페이지(mmfit.github.io)의 내려받기 링크로 배포된다. **이용 조건이 글로 적혀 있는 것을 찾지 못했다.** 위 Zenodo 배포본에는 라벨 파일이 없으므로, 영상의 CC BY 4.0이 라벨에도 적용된다고 보지 않았다 |

### 쓴 방법

- RGB 영상의 세션 3개에서 운동마다 한 구간씩 12편을 골라, 고정해 둔 모델 12개로 예측했다. 구간의 시작과 끝은 라벨 묶음의 프레임 번호로 정했다.
- 라벨의 이용 조건을 확인하지 못한 상태에서 이 평가를 했다. 라벨은 구간을 고르는 데만 썼다.
- 세션 3개에 찍힌 사람이 몇 명인지는 공개된 자료로 확인할 수 없었다.

### 저장소에 넣은 것과 넣지 않은 것

| 넣은 것 | 모델별 집계 결과 표 (`results/F08/external/`): 정답 수, Macro-F1, 혼동행렬 |
|---|---|
| 넣지 않은 것 | MM-Fit의 영상, 라벨 파일, 라벨에서 만든 구간 목록, 영상별 좌표, 영상별 예측 표 |

보고서와 데모 영상에도 MM-Fit 참가자의 화면을 쓰지 않았다.

## 4. 인용할 때

이 저장소의 좌표 자료(`data/`)를 쓸 때는 1절의 원본 데이터셋을 인용하고 CC BY 4.0과 위의 바꾼 점을 함께 적어 주면 된다.

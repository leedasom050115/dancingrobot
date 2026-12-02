# MediaPipe → Booster K1 리타게팅

MediaPipe Pose로 뽑은 사람 관절 좌표(CSV)를 Booster K1(22 DoF) 관절각으로 바꾸고 MuJoCo에서 바로 재생합니다.
로봇의 위팔·아래팔·허벅지·정강이 방향이 사람과 같아지도록 프레임마다 관절각을 최적화하고, 사람의 이동과 점프에 맞춰 몸통을 움직입니다.

## 실행 방법

Python 3.10, `numpy`, `scipy`, `mujoco` (테스트 버전: numpy 1.26.4, scipy 1.15.3, mujoco 3.14.0)

```bash
pip install numpy scipy mujoco
```

로봇 모델을 상대 경로(`robots/K1/K1_22dof.xml`)로 읽기 때문에 **이 폴더에서** 실행해야 합니다.

```bash
python retarget.py sample1_data.csv                     # 변환 후 키네마틱 재생 (반복)
python retarget.py sample1_data.csv --save joints.csv   # 결과 CSV도 저장
python retarget.py sample1_data.csv --physics           # 물리 재생 (몸통 고정 + PD)
python retarget.py sample1_data.csv --physics --headless  # 뷰어 없이 추종 오차만 출력
python retarget.py sample1_data.csv --once              # 반복 없이 한 번만 재생
python retarget.py sample1_data.csv --sigma 0           # 떨림 줄이기 끄기 (기본 1.0)

python BoosterK1.py play joints.csv                     # 저장한 결과 재생
python BoosterK1.py info                                # 관절 이름·범위
python BoosterK1.py show                                # T-pose + 관절 축
```

## CSV 형식

### 입력 (MediaPipe)

한 행에 프레임 하나의 관절 하나가 들어갑니다. 즉 프레임마다 33행이고, 쓰는 열은 다음과 같습니다(다른 열은 무시합니다).

| 열 | 내용 |
|---|---|
| `frame` | 프레임 번호 |
| `time_sec` | 프레임 시간 (초) |
| `joint` | MediaPipe Pose 랜드마크 이름 (`NOSE`, `LEFT_SHOULDER`, … `RIGHT_FOOT_INDEX`) |
| `world_x`, `world_y`, `world_z` | world 좌표 (m, 골반 가운데가 원점, y가 아래) |
| `x_norm`, `y_norm` | 화면 좌표 (0~1) |
| `visibility` | 0~1 (낮으면 가려진 관절로 보고 더 강하게 스무딩) |
| `hip_center_depth` | 카메라에서 골반 가운데까지의 깊이 (m). **모든 행에 있어야 함** |

### 출력 (`--save`, BoosterK1.py 형식)

`frame, timestamp_ms, root_pos_x, root_pos_y, root_pos_z, root_quat_x, root_quat_y, root_quat_z, root_quat_w`에 이어 관절 22개(rad)가 옵니다.
`motions/K1/*.csv` 공식 예제와 같은 형식이고, `BoosterK1.py`는 헤더 이름으로 열을 찾습니다.

## 파일별 역할

| 파일 | 역할 |
|---|---|
| `parse.py` | **입력.** MediaPipe CSV를 읽고 스무딩한 뒤 사람의 화면 속 이동을 계산합니다. `read_mediapipe()`가 `(times, pts, track)`을 돌려주며, 입력 방식을 바꿀 때는 이 반환 형식만 지키면 됩니다. |
| `retarget.py` | **리타게팅 (실행 파일).** 팔·다리·발목 최적화, 머리 각도, 몸통 위치·회전, 이동·점프 처리를 하고 결과를 저장하거나 재생합니다. |
| `k1_model.py` | K1 모델 도구입니다. 관절각을 넣으면 관절·손끝 위치를 돌려줍니다. |
| `BoosterK1.py` | 재생기입니다. 키네마틱/물리 재생과 CSV 읽기를 맡고, 단독으로도 실행할 수 있습니다. |

튜닝 상수(`SIGMA_HIDDEN`, `PRIOR`, `JUMP_THR`, `JUMP_WINDOW` 등)는 각 파일 맨 위에 있습니다.

## 로봇 모델

`robots/`, `motions/`, `src/`는 [BoosterRobotics/booster_assets](https://github.com/BoosterRobotics/booster_assets) (MIT, `LICENSE`)의 파일입니다.

# Dance Pose Extraction Pipeline

**웹캠 또는 MP4 → MediaPipe Pose → 33개 관절 좌표 → CSV/JSONL + 스켈레톤 영상**을 추출하는 연구용 코드입니다.

> **현재 범위:** Depth Anything 및 로봇 관절 매핑은 포함되어 있지 않습니다. `mediapipe_z`와 `world_z`는 MediaPipe 자체의 3D 추정치로, Depth Anything 깊이맵 결과가 아닙니다.

## 프로젝트 구조

```text
dance_project/
├── total_pipeline.py           # 웹캠/MP4 관절 추출 통합 코드
├── pose_landmarker_full.task   # MediaPipe 자세 추정 모델
├── requirements.txt            # Python 의존성
├── README.md                   # 프로젝트 안내
├── .gitignore                  # 개인 영상/생성 데이터 업로드 방지
├── input/
│   └── .gitkeep                # 빈 폴더를 GitHub에도 남기기
└── output/
    ├── .gitkeep
    └── pose_only/
        └── .gitkeep
```

`input/`, `output/`, `output/pose_only/`의 **폴더 구조는 GitHub에 남지만**, 개인 영상과 생성된 데이터는 Git에서 제외됩니다. `.gitkeep` 파일은 삭제하지 마세요.

## 설치 (Windows PowerShell / VS Code 터미널)

Python 3.11 환경에서 프로젝트 폴더를 열고 실행하세요.

```powershell
python -m pip install -r requirements.txt
```

## 실행

**원격 PC에서 안전하게 30프레임 테스트** (미리보기 기본 OFF):

```powershell
python total_pipeline.py --source webcam --width 320 --max-frames 30
```

**웹캠 화면을 보면서 30초 테스트** (로컬 PC 권장):

```powershell
python total_pipeline.py --source webcam --width 320 --max-frames 0 --max-seconds 30 --preview
```

**MP4 분석** (`input`에 직접 영상 파일을 넣어야 함):

```powershell
python total_pipeline.py --source input/sample3_10sec.mp4 --max-frames 60
```

- `--cam-index 1`: 카메라가 여러 개라면 다른 카메라 번호로 시험합니다.
- `--preview`: 미리보기 창 표시. 화면 창에서 `Q`를 누르면 종료합니다.
- `--max-frames 0 --max-seconds 0`: 무제한 처리(원격 PC에서 충분한 확인 전 비권장).
- 영상 파일을 지정하지 않으면 기본적으로 웹캠을 사용합니다.

## 생성 결과

`output/pose_only/<실행이름>/` 폴더에 다음 결과를 저장합니다.

- `<실행이름>_data.csv`: 관절별 정규화 좌표, MediaPipe World 좌표, 가시성, 처리시간 등
- `<실행이름>_frames.jsonl`: 프레임별 33개 관절 정보 (다음 단계 연계용)
- `<실행이름>_skeleton.mp4`: 관절 연결 스켈레톤 영상

웹캠 촬영 시 사람 검출에 실패한 프레임도 데이터에 남으며, 추적 데이터가 없는 관절 필드는 빈 값으로 기록됩니다.

## 주의사항

- 웹캠 화면이 검게 나오면 먼저 연구실 PC의 **Windows 카메라 앱**에서 카메라가 정상인지 확인하세요. 원격 PC의 카메라는 원격 접속 노트북의 카메라와 다를 수 있습니다.
- 원격 접속 중에는 먼저 짧은 실행 제한 및 미리보기 OFF 설정을 권장합니다.
- GitHub에는 **input 영상 및 output 결과를 업로드하지 마세요**. `.gitignore`는 git 기반 업로드에 적용되며, 웹 화면에서 수동으로 파일을 선택해 업로드할 경우에는 원하지 않는 파일을 직접 제외해야 합니다.
- 포함된 `pose_landmarker_full.task` 모델의 재배포·공개 조건을 확인하고 처음에는 **Private** 저장소에 올리세요.
- 연구실 PC 웹캠 실측 FPS나 실제 동작 안정성은 아직 검증되지 않았습니다.

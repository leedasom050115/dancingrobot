# -*- coding: utf-8 -*-
"""Webcam or MP4 -> MediaPipe pose extraction (Depth Anything DISABLED).

Run from the dance_project folder:
    python total_pipeline.py --source webcam --width 320 --max-frames 60
    python total_pipeline.py --source input/sample3_10sec.mp4 --max-frames 60

For a remote-computer test, live preview is OFF by default, and webcam input
stops automatically after 60 frames or 15 seconds unless you set other limits.

Outputs: *_data.csv, *_frames.jsonl, *_skeleton.mp4.
No depth model, PyTorch, or transformers are imported or executed.
MediaPipe's mediapipe_z / world_z are POSE z estimates, not Depth Anything depth.
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
POSE_MODEL = ROOT / "pose_landmarker_full.task"
OUTPUT_ROOT = ROOT / "output" / "pose_only"
VISIBILITY_THRESHOLD = 0.3

JOINT_NAMES = [
    "NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER", "RIGHT_EYE", "RIGHT_EYE_OUTER",
    "LEFT_EAR", "RIGHT_EAR", "MOUTH_LEFT", "MOUTH_RIGHT",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_PINKY", "RIGHT_PINKY",
    "LEFT_INDEX", "RIGHT_INDEX", "LEFT_THUMB", "RIGHT_THUMB",
    "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
]

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
]

CSV_FIELDS = [
    "video", "frame", "time_sec", "timestamp_ms", "joint_id", "joint",
    "x_norm", "y_norm", "mediapipe_z", "visibility",
    "world_x", "world_y", "world_z", "pose_detected",
    "landmark_valid", "processing_ms",
]


def unique_output_dir(base_name):
    """Make a new directory instead of overwriting old runs."""
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT_ROOT / base_name
    n = 2
    while target.exists():
        target = OUTPUT_ROOT / f"{base_name}_run{n}"
        n += 1
    target.mkdir()
    return target


def finite_or_blank(value):
    if value is None:
        return ""
    try:
        value = float(value)
    except (ValueError, TypeError):
        return ""
    return value if np.isfinite(value) else ""


def create_landmarker():
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def pose_from_frame(frame, landmarker, frame_index, time_sec, timestamp_ms, name):
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=np.ascontiguousarray(rgb))
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    detected = bool(result.pose_landmarks)
    overlay = frame.copy()
    packet = {
        "source": name,
        "frame": frame_index,
        "time_sec": round(time_sec, 6),
        "timestamp_ms": timestamp_ms,
        "pose_detected": detected,
        "landmarks": [],
    }

    if not detected:
        return packet, overlay

    landmarks = result.pose_landmarks[0]
    worlds = result.pose_world_landmarks[0] if result.pose_world_landmarks else None

    for a, b in POSE_CONNECTIONS:
        p, q = landmarks[a], landmarks[b]
        if (p.visibility >= VISIBILITY_THRESHOLD
                and q.visibility >= VISIBILITY_THRESHOLD):
            pxy = (int(p.x * width), int(p.y * height))
            qxy = (int(q.x * width), int(q.y * height))
            cv2.line(overlay, pxy, qxy, (255, 255, 255), 2, cv2.LINE_AA)

    for joint_id, landmark in enumerate(landmarks):
        px, py = int(landmark.x * width), int(landmark.y * height)
        valid = bool(landmark.visibility >= VISIBILITY_THRESHOLD
                     and 0 <= px < width and 0 <= py < height)
        if valid:
            cv2.circle(overlay, (px, py), 4, (0, 255, 255), -1, cv2.LINE_AA)
        world = worlds[joint_id] if worlds is not None else None
        packet["landmarks"].append({
            "joint_id": joint_id,
            "joint": JOINT_NAMES[joint_id],
            "x_norm": finite_or_blank(landmark.x),
            "y_norm": finite_or_blank(landmark.y),
            "mediapipe_z": finite_or_blank(landmark.z),
            "visibility": finite_or_blank(landmark.visibility),
            "world_x": finite_or_blank(world.x if world else None),
            "world_y": finite_or_blank(world.y if world else None),
            "world_z": finite_or_blank(world.z if world else None),
            "landmark_valid": valid,
        })
    return packet, overlay


def write_frame_rows(writer, packet, elapsed_ms):
    by_id = {j["joint_id"]: j for j in packet["landmarks"]}
    for i, name in enumerate(JOINT_NAMES):
        row = {
            "video": packet["source"],
            "frame": packet["frame"],
            "time_sec": packet["time_sec"],
            "timestamp_ms": packet["timestamp_ms"],
            "joint_id": i,
            "joint": name,
            "pose_detected": packet["pose_detected"],
            "landmark_valid": False,
            "processing_ms": round(elapsed_ms, 2),
        }
        row.update(by_id.get(i, {}))
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Webcam/MP4 -> MediaPipe pose only")
    parser.add_argument("--source", default="webcam", help="webcam 또는 input/동영상.mp4")
    parser.add_argument("--cam-index", type=int, default=0, help="웹캠 장치 번호")
    parser.add_argument("--width", type=int, default=480,
                        help="처리 영상 최대 가로 크기 (기본 480; 테스트는 320 권장)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="최대 프레임 수 (웹캠 기본 60, 영상 기본 전체; 0=제한 없음)")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="웹캠 최대 실행 초 (기본 15; 0=제한 없음)")
    parser.add_argument("--preview", action="store_true",
                        help="미리보기 창 표시 (원격 접속 중에는 비추천)")
    parser.add_argument("--no-video-save", action="store_true",
                        help="스켈레톤 MP4 저장 생략")
    parser.add_argument("--name", default=None, help="결과 저장 이름")
    args = parser.parse_args()

    if not POSE_MODEL.is_file():
        parser.error(f"모델 파일 없음: {POSE_MODEL}")
    if args.width < 64:
        parser.error("--width는 64 이상이어야 합니다")
    if args.max_frames is not None and args.max_frames < 0:
        parser.error("--max-frames는 0 이상이어야 합니다")
    if args.max_seconds is not None and args.max_seconds < 0:
        parser.error("--max-seconds는 0 이상이어야 합니다")

    is_webcam = args.source.lower() in ("webcam", "camera")
    max_frames = (60 if is_webcam else 0) if args.max_frames is None else args.max_frames
    max_seconds = (15.0 if is_webcam else 0.0) if args.max_seconds is None else args.max_seconds

    if is_webcam:
        source = args.cam_index
        name = args.name or datetime.now().strftime("webcam_%Y%m%d_%H%M%S")
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        video_path = Path(args.source)
        if not video_path.is_absolute():
            video_path = ROOT / video_path
        if not video_path.is_file():
            parser.error(f"입력 영상 없음: {video_path}")
        name = args.name or video_path.stem
        cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("입력 영상/카메라 열기 실패. 원격 PC에 카메라가 연결되어 있는지 확인하세요.")

    out_dir = unique_output_dir(name)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(video_fps) or video_fps <= 0:
        video_fps = 30.0
    # Webcam FPS is a recording convention, not necessarily a real-time measurement.
    save_fps = min(max(video_fps, 1.0), 30.0) if not is_webcam else 10.0

    writer = None
    frame_idx = 0
    recognized = 0
    prev_timestamp = -1
    started = time.perf_counter()
    print("[Pose-only] Depth Anything 미사용 / Preview 기본 OFF")
    print("결과 저장:", out_dir)
    print("웹캠 모드 기본 제한: 60프레임 또는 15초") if is_webcam else None

    try:
        with create_landmarker() as landmarker:
            started = time.perf_counter()
            with (out_dir / f"{name}_data.csv").open("w", encoding="utf-8-sig", newline="") as csv_f, \
                 (out_dir / f"{name}_frames.jsonl").open("w", encoding="utf-8") as jsonl_f:
                csv_writer = csv.DictWriter(csv_f, fieldnames=CSV_FIELDS)
                csv_writer.writeheader()
                while True:
                    if max_frames and frame_idx >= max_frames:
                        break
                    if is_webcam and max_seconds and time.perf_counter() - started >= max_seconds:
                        break
                    ok, captured = cap.read()
                    if not ok:
                        print("영상 종료 또는 카메라 프레임 읽기 실패")
                        break
                    if captured.shape[1] > args.width:
                        new_h = max(1, round(captured.shape[0] * args.width / captured.shape[1]))
                        frame = cv2.resize(captured, (args.width, new_h), interpolation=cv2.INTER_AREA)
                    else:
                        frame = captured
                    time_sec = (time.perf_counter() - started) if is_webcam else frame_idx / video_fps
                    timestamp_ms = max(prev_timestamp + 1, int(round(time_sec * 1000)))
                    prev_timestamp = timestamp_ms
                    t0 = time.perf_counter()
                    packet, overlay = pose_from_frame(frame, landmarker, frame_idx,
                                                      time_sec, timestamp_ms, name)
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    packet["processing_ms"] = round(elapsed_ms, 2)
                    recognized += int(packet["pose_detected"])
                    jsonl_f.write(json.dumps(packet, ensure_ascii=False) + "\n")
                    write_frame_rows(csv_writer, packet, elapsed_ms)
                    if frame_idx % 10 == 0:
                        csv_f.flush()
                        jsonl_f.flush()
                    if not args.no_video_save:
                        if writer is None:
                            height, width = overlay.shape[:2]
                            writer = cv2.VideoWriter(
                                str(out_dir / f"{name}_skeleton.mp4"),
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                save_fps, (width, height),
                            )
                            if not writer.isOpened():
                                raise RuntimeError("스켈레톤 영상 저장 파일을 열 수 없습니다")
                        writer.write(overlay)
                    if args.preview:
                        cv2.imshow("MediaPipe Pose Only (Q to quit)", overlay)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            frame_idx += 1
                            break
                    frame_idx += 1
                    if frame_idx % 10 == 0:
                        print(f"처리 {frame_idx}프레임 / 자세 인식 {recognized}프레임 / {elapsed_ms:.1f}ms")
    except KeyboardInterrupt:
        print("사용자가 Ctrl+C로 종료했습니다. 지금까지 추출한 결과를 보관합니다.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.preview:
            cv2.destroyAllWindows()

    print(f"완료: {frame_idx}프레임 / 자세 인식 {recognized}프레임")
    print(f"CSV/JSONL/스켈레톤 저장 폴더: {out_dir}")
    print("주의: mediapipe_z, world_z는 MediaPipe 추정치이고 Depth Anything 출력이 아닙니다.")


if __name__ == "__main__":
    main()

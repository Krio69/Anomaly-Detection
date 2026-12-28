# MediaPipeSkeleton/src/main.py
import cv2
import time
import os
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np

from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from pose_utils import get_skeleton, draw_skeleton

from config import (
    ENABLE_LIVE_STREAM,
    LIVE_STREAM_URL,
    ENABLE_DEBUG_IMAGES,
    ENABLE_TRACK_CROPS,
    YOLO_MODEL,
)

HEADLESS_MODE = os.getenv("HEADLESS", "false").lower() == "true"
B_ENABLE_DEBUG_MODE = False
SHOW_VISUALS_DEFAULT = True
CONF_THRES = 0.3


def pose_to_vec(pose_landmarks):
    """(132,) float32 vector: 33 landmarks * (x, y, z, visibility)."""
    vec = np.zeros((33, 4), dtype=np.float32)
    for i, lm in enumerate(pose_landmarks.landmark):
        vec[i, 0] = lm.x
        vec[i, 1] = lm.y
        vec[i, 2] = lm.z
        vec[i, 3] = lm.visibility
    return vec.reshape(-1)


class TimingStats:
    def __init__(self):
        self.yolo_times = []
        self.mediapipe_times = []
        self.deepsort_times = []
        self.frame_times = []
        self.people_processed = 0

    def add_yolo(self, ms): self.yolo_times.append(ms)
    def add_mediapipe(self, ms): self.mediapipe_times.append(ms)
    def add_deepsort(self, ms): self.deepsort_times.append(ms)
    def add_frame_time(self, ms): self.frame_times.append(ms)

    def report(self):
        report_text = "\n" + "=" * 60 + "\n"
        report_text += "PERFORMANCE ANALYSIS REPORT\n"
        report_text += "=" * 60 + "\n\n"

        if self.yolo_times:
            avg_yolo = sum(self.yolo_times) / len(self.yolo_times)
            report_text += f"YOLO Detection:\n  Frames processed: {len(self.yolo_times)}\n  Avg time: {avg_yolo:.2f}ms\n\n"

        if self.mediapipe_times:
            avg_mp = sum(self.mediapipe_times) / len(self.mediapipe_times)
            report_text += f"MediaPipe Pose:\n  People processed: {self.people_processed}\n  Avg time: {avg_mp:.2f}ms\n\n"

        if self.frame_times:
            avg_frame = sum(self.frame_times) / len(self.frame_times)
            report_text += f"Frame Processing:\n  Total frames: {len(self.frame_times)}\n  Avg FPS: {1000 / avg_frame:.2f}\n"

        return report_text


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_path", default="")
    ap.add_argument("--out_root", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--run_name", default="")
    ap.add_argument("--no_visuals", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    timing_stats = TimingStats()
    show_visuals = SHOW_VISUALS_DEFAULT and (not args.no_visuals)

    print(f"[CONFIG] Loading YOLO model: {YOLO_MODEL}")
    yolo_detector = YOLO(YOLO_MODEL)

    print("[CONFIG] Initializing DeepSort tracker...")
    tracker_memory = DeepSort(max_age=30, n_init=1, embedder="mobilenet", embedder_gpu=False, bgr=True)

    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_root = Path(args.out_root) if args.out_root else (project_dir / "output")
    out_root = out_root.resolve()

    if args.video_path:
        video_path = args.video_path
        source_name = Path(video_path).stem
    elif ENABLE_LIVE_STREAM:
        video_path = LIVE_STREAM_URL
        source_name = "live_stream"
    else:
        video_path = str(project_dir / "input" / "videos" / "unlabeled" / "testing.mp4")
        source_name = Path(video_path).stem

    run_name = args.run_name if args.run_name else source_name
    output_dir = out_root / run_name / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[CONFIG] Timestamped Output directory: {output_dir}")
    print("-" * 70)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Error: Could not open video at {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_input = cap.get(cv2.CAP_PROP_FPS) or 30.0

    recorder = None
    if show_visuals:
        recorder = cv2.VideoWriter(str(output_dir / "full_result.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_input, (width, height))

    window_name = "Multi-Person Tracking Collector"
    if show_visuals and (not HEADLESS_MODE):
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    track_history_count = {}
    frame_number = 0

    while cap.isOpened():
        frame_start_time = time.perf_counter()
        success, current_image = cap.read()
        if not success:
            break

        frame_number += 1
        canvas = current_image.copy()

        # 1. Object Detection
        yolo_start = time.perf_counter()
        raw_detections = yolo_detector(current_image, classes=0, conf=CONF_THRES, verbose=False)[0]
        timing_stats.add_yolo((time.perf_counter() - yolo_start) * 1000.0)

        yolo_boxes = []
        for box in raw_detections.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            yolo_boxes.append([[x1, y1, x2 - x1, y2 - y1], conf, [0.0] * 128])

        # 2. Frame Tracking Linkage
        track_start = time.perf_counter()
        tracks = tracker_memory.update_tracks(yolo_boxes, frame=current_image)
        timing_stats.add_deepsort((time.perf_counter() - track_start) * 1000.0)

        usable_tracks = [t for t in tracks if t.to_ltrb() is not None]

        # Log frame meta header if tracks are present
        if usable_tracks:
            print(f"\n[FRAME {frame_number:04d}] Processing {len(usable_tracks)} active tracks:")

        for track in usable_tracks:
            person_id = track.track_id
            tx1, ty1, tx2, ty2 = map(int, track.to_ltrb())

            track_history_count[person_id] = track_history_count.get(person_id, 0) + 1
            current_persistence = track_history_count[person_id]

            pad_w, pad_h = int((tx2 - tx1) * 0.15), int((ty2 - ty1) * 0.15)
            ys, ye = max(0, ty1 - pad_h), min(height, ty2 + pad_h)
            xs, xe = max(0, tx1 - pad_w), min(width, tx2 + pad_w)
            person_crop = current_image[ys:ye, xs:xe].copy()

            if person_crop.size == 0:
                continue

            # 3. MediaPipe Analytics
            mp_start = time.perf_counter()
            pose_data = get_skeleton(person_crop)
            timing_stats.add_mediapipe((time.perf_counter() - mp_start) * 1000.0)
            timing_stats.people_processed += 1

            # Count extracted keypoints
            num_landmarks = len(pose_data.pose_landmarks.landmark) if (pose_data and pose_data.pose_landmarks) else 0

            # 4. Target Persistence Collection & Logging
            if current_persistence >= 30:
                track_folder_path = output_dir / f"track_id_{person_id}"
                track_folder_path.mkdir(parents=True, exist_ok=True)

                # Save cropped image frame
                crop_img_name = f"frame_{current_persistence:04d}.jpg"
                cv2.imwrite(str(track_folder_path / crop_img_name), person_crop)

                if num_landmarks > 0:
                    # Notify bounding box assignment and keypoint count
                    print(f"  └─ Track ID {person_id:2s} ({current_persistence:3d}f) -> BBox [{tx1}, {ty1}, {tx2}, {ty2}] SENT for skeleton processing. Keypoints obtained: {num_landmarks}")
                    
                    flat_coordinates = pose_to_vec(pose_data.pose_landmarks)
                    coords_text_path = track_folder_path / "skeleton_coords.txt"
                    line_string = " ".join(f"{val:.6f}" for val in flat_coordinates)
                    with open(coords_text_path, "a") as txt_file:
                        txt_file.write(line_string + "\n")
                else:
                    print(f"  └─ Track ID {person_id:2s} ({current_persistence:3d}f) -> BBox [{tx1}, {ty1}, {tx2}, {ty2}] SENT for skeleton processing. [WARN] No landmarks detected.")
            else:
                # Log status for tracks warming up to the storage limit
                print(f"  └─ Track ID {person_id:2s} ({current_persistence:3d}f) -> Warming up (30 frames needed). Keypoints: {num_landmarks}")

            if show_visuals:
                if pose_data and pose_data.pose_landmarks:
                    person_crop = draw_skeleton(person_crop, pose_data)
                canvas[ys:ye, xs:xe] = person_crop
                cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), (0, 255, 0), 2)
                cv2.putSmallText = cv2.putText(canvas, f"ID: {person_id} ({current_persistence}f)", (tx1, max(0, ty1 - 10)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        if show_visuals and (not HEADLESS_MODE):
            cv2.imshow(window_name, canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n[EXIT] Processing interrupted by user.")
                break

        if recorder:
            recorder.write(canvas)
            
        timing_stats.add_frame_time((time.perf_counter() - frame_start_time) * 1000.0)

    cap.release()
    if recorder:
        recorder.release()
    if show_visuals and (not HEADLESS_MODE):
        cv2.destroyAllWindows()

    # Output final summary profile reports
    print(timing_stats.report())
    print(f"[DONE] Processing Complete. Custom Track ID profiles generated inside: {output_dir}")


if __name__ == "__main__":
    main()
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

# Headless only when explicitly requested
HEADLESS_MODE = os.getenv("HEADLESS", "false").lower() == "true"

# --- DEFAULTS (can be overridden by CLI flags) ---
B_ENABLE_DEBUG_MODE = False   # Space: play/pause, S: step (GUI only)
SHOW_VISUALS_DEFAULT = True   # can be disabled via --no_visuals
CONF_THRES = 0.3              # YOLO confidence


# ----------------------------
# Pose saving helpers
# ----------------------------
def pose_to_vec(pose_landmarks):
    """(132,) float32 vector: 33 landmarks * (x, y, z, visibility)."""
    vec = np.zeros((33, 4), dtype=np.float32)
    for i, lm in enumerate(pose_landmarks.landmark):
        vec[i, 0] = lm.x
        vec[i, 1] = lm.y
        vec[i, 2] = lm.z
        vec[i, 3] = lm.visibility
    return vec.reshape(-1)


def save_track_npz(output_dir, track_id, frames, X):
    """Save one track: frames (T,), X (T,132)."""
    out_path = os.path.join(output_dir, f"track_{track_id}.npz")
    np.savez_compressed(
        out_path,
        frames=np.asarray(frames, dtype=np.int32),
        X=np.asarray(X, dtype=np.float32),
    )


# --- TIMING STATISTICS ---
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
            report_text += "YOLO Detection:\n"
            report_text += f"  Frames processed: {len(self.yolo_times)}\n"
            report_text += f"  Avg time: {avg_yolo:.2f}ms\n"
            report_text += f"  Min time: {min(self.yolo_times):.2f}ms\n"
            report_text += f"  Max time: {max(self.yolo_times):.2f}ms\n"
            report_text += f"  Total time: {sum(self.yolo_times):.2f}ms\n\n"

        if self.mediapipe_times:
            avg_mp = sum(self.mediapipe_times) / len(self.mediapipe_times)
            report_text += "MediaPipe Pose Estimation:\n"
            report_text += f"  People processed: {len(self.mediapipe_times)}\n"
            report_text += f"  Avg time: {avg_mp:.2f}ms\n"
            report_text += f"  Min time: {min(self.mediapipe_times):.2f}ms\n"
            report_text += f"  Max time: {max(self.mediapipe_times):.2f}ms\n"
            report_text += f"  Total time: {sum(self.mediapipe_times):.2f}ms\n\n"

        if self.deepsort_times:
            avg_ds = sum(self.deepsort_times) / len(self.deepsort_times)
            report_text += "DeepSort Tracking:\n"
            report_text += f"  Frames processed: {len(self.deepsort_times)}\n"
            report_text += f"  Avg time: {avg_ds:.2f}ms\n\n"

        if self.frame_times:
            avg_frame = sum(self.frame_times) / len(self.frame_times)
            report_text += "Frame Processing:\n"
            report_text += f"  Total frames: {len(self.frame_times)}\n"
            report_text += f"  Avg frame time: {avg_frame:.2f}ms\n"
            report_text += f"  Avg FPS: {1000 / avg_frame:.2f}\n\n"

        report_text += f"Total people processed: {self.people_processed}\n"
        report_text += "=" * 60 + "\n"
        return report_text


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_path", default="", help="Override config video source with a local file path.")
    ap.add_argument("--out_root", default="", help="Root output directory. Default: <project>/output")
    ap.add_argument("--label", default="", help="Optional label subfolder (e.g., normal or abnormal).")
    ap.add_argument("--run_name", default="", help="Optional run name subfolder (default: video filename).")
    ap.add_argument("--no_visuals", action="store_true", help="Disable GUI and recording (faster).")
    return ap.parse_args()


def main():
    args = parse_args()
    timing_stats = TimingStats()

    show_visuals = SHOW_VISUALS_DEFAULT and (not args.no_visuals)

    print(f"[CONFIG] Loading YOLO model: {YOLO_MODEL}")
    yolo_detector = YOLO(YOLO_MODEL)

    print("[CONFIG] Initializing DeepSort tracker...")
    tracker_memory = DeepSort(
        max_age=5,
        embedder="mobilenet",
        embedder_gpu=False,
        bgr=True,
    )

    # --- Directories ---
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")

    out_root = Path(args.out_root) if args.out_root else (project_dir / "output")
    out_root = out_root.resolve()

    # --- Video source selection ---
    if args.video_path:
        video_path = args.video_path
        source_name = Path(video_path).stem
        print(f"[CONFIG] Using CLI video: {video_path}")
    elif ENABLE_LIVE_STREAM:
        video_path = LIVE_STREAM_URL
        source_name = "live_stream"
        print("[CONFIG] Live stream mode ENABLED")
        print(f"[CONFIG] Connecting to: {LIVE_STREAM_URL}")
    else:
        video_path = str(project_dir / "input" / "testing.mp4")
        source_name = Path(video_path).stem
        print("[CONFIG] Live stream mode DISABLED")
        print(f"[CONFIG] Using local video: {video_path}")

    run_name = args.run_name if args.run_name else source_name

    # out_root/<label>/<run_name>/<timestamp>/
    parts = [out_root]
    if args.label:
        parts.append(Path(args.label))
    parts.append(Path(run_name))
    parts.append(Path(timestamp))
    output_dir = Path(*parts)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[CONFIG] Output directory: {output_dir}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Error: Could not open video at {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_input = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"[CONFIG] Video resolution: {width}x{height} @ {fps_input} FPS")

    print(f"[CONFIG] Debug images: {'ENABLED' if ENABLE_DEBUG_IMAGES else 'DISABLED'}")
    print(f"[CONFIG] Track crops: {'ENABLED' if ENABLE_TRACK_CROPS else 'DISABLED'}")
    print(f"[CONFIG] Headless: {HEADLESS_MODE}")
    print(f"[CONFIG] Visuals: {show_visuals}")

    recorder = None
    if show_visuals:
        recorder = cv2.VideoWriter(
            str(output_dir / "full_result.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps_input,
            (width, height),
        )

    window_name = "Multi-Person Debug Pipeline"
    if show_visuals and (not HEADLESS_MODE):
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.waitKey(1)
            print("[CONFIG] OpenCV window created successfully.")
        except Exception as e:
            print(f"[WARN] OpenCV GUI window could not be created: {e}")

    # Buffers for saving numeric sequences
    track_buffers = {}  # track_id -> {"frames": [...], "X": [...]}

    # --- Loop ---
    is_paused = B_ENABLE_DEBUG_MODE
    step_once = False
    frame_number = 0
    last_render = None

    if not HEADLESS_MODE:
        print("Controls: [SPACE] Play/Pause | [S] Step 1 Frame | [Q] Quit")

    while cap.isOpened():
        if not HEADLESS_MODE:
            wait = 0 if is_paused else 1
            key = cv2.waitKey(wait) & 0xFF
            if key == ord("q"):
                print("[EXIT] Quit requested.")
                break
            elif key == ord(" "):
                is_paused = not is_paused
                print(f"[CTRL] {'PAUSED' if is_paused else 'RUNNING'}")
            elif key == ord("s"):
                step_once = True
                is_paused = True
                print("[CTRL] STEP 1 FRAME")

        should_advance = (not is_paused) or step_once
        if not should_advance:
            if show_visuals and (not HEADLESS_MODE) and last_render is not None:
                cv2.imshow(window_name, last_render)
                cv2.waitKey(1)
            continue

        step_once = False

        frame_start = time.perf_counter()
        success, current_image = cap.read()
        if not success:
            print("Video finished.")
            break

        frame_number += 1
        canvas = current_image.copy()

        # YOLO
        yolo_start = time.perf_counter()
        raw_detections = yolo_detector(current_image, classes=0, conf=CONF_THRES, verbose=False)[0]
        yolo_time = (time.perf_counter() - yolo_start) * 1000.0
        timing_stats.add_yolo(yolo_time)

        yolo_boxes = []
        for box in raw_detections.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            if show_visuals:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 1)
            yolo_boxes.append([[x1, y1, x2 - x1, y2 - y1], conf, [0.0] * 128])

        # DeepSORT
        track_start = time.perf_counter()
        tracks = tracker_memory.update_tracks(yolo_boxes, frame=current_image)
        track_time = (time.perf_counter() - track_start) * 1000.0
        timing_stats.add_deepsort(track_time)

        confirmed_tracks = [t for t in tracks if t.is_confirmed()]

        # MediaPipe per track
        for track in confirmed_tracks:
            person_id = track.track_id
            tx1, ty1, tx2, ty2 = map(int, track.to_ltrb())

            pad_w, pad_h = int((tx2 - tx1) * 0.15), int((ty2 - ty1) * 0.15)
            ys, ye = max(0, ty1 - pad_h), min(height, ty2 + pad_h)
            xs, xe = max(0, tx1 - pad_w), min(width, tx2 + pad_w)

            person_crop = current_image[ys:ye, xs:xe].copy()
            if person_crop.size == 0:
                continue

            mp_start = time.perf_counter()
            pose_data = get_skeleton(person_crop)
            mp_time = (time.perf_counter() - mp_start) * 1000.0
            timing_stats.add_mediapipe(mp_time)
            timing_stats.people_processed += 1

            keypoints_found = 0
            if pose_data and pose_data.pose_landmarks:
                keypoints_found = len(pose_data.pose_landmarks.landmark)

                # Save numeric pose vector
                buf = track_buffers.setdefault(person_id, {"frames": [], "X": []})
                buf["frames"].append(frame_number)
                buf["X"].append(pose_to_vec(pose_data.pose_landmarks))

                if show_visuals:
                    person_crop = draw_skeleton(person_crop, pose_data)

            base_filename = f"track_{person_id}_frame_{frame_number:06d}"

            if ENABLE_TRACK_CROPS:
                cv2.imwrite(str(output_dir / f"{base_filename}.jpg"), person_crop)

            if ENABLE_DEBUG_IMAGES:
                with open(str(output_dir / f"{base_filename}.txt"), "w") as f:
                    f.write(f"Frame: {frame_number}\nTrackID: {person_id}\n")
                    f.write(f"YOLO_ms: {yolo_time:.2f}\nDeepSort_ms: {track_time:.2f}\n")
                    f.write(f"MediaPipe_ms: {mp_time:.2f}\n")
                    f.write(f"SkeletonPoints: {keypoints_found}\n")

            if show_visuals:
                canvas[ys:ye, xs:xe] = person_crop
                cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), (0, 255, 0), 2)
                cv2.putText(
                    canvas,
                    f"ID: {person_id}",
                    (tx1, max(0, ty1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2,
                )

        frame_time = (time.perf_counter() - frame_start) * 1000.0
        timing_stats.add_frame_time(frame_time)

        if show_visuals and (not HEADLESS_MODE):
            cv2.putText(
                canvas,
                f"Frame: {frame_number}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow(window_name, canvas)
            cv2.waitKey(1)

        if recorder:
            recorder.write(canvas)

        last_render = canvas

    # --- Cleanup ---
    cap.release()
    if recorder:
        recorder.release()

    if show_visuals and (not HEADLESS_MODE):
        try:
            cv2.destroyAllWindows()
        except Exception as e:
            print(f"[WARN] cv2.destroyAllWindows() failed (ignored): {e}")

    # --- Save numeric sequences ---
    saved = 0
    for tid, buf in track_buffers.items():
        if len(buf["X"]) == 0:
            continue
        save_track_npz(str(output_dir), tid, buf["frames"], buf["X"])
        saved += 1
    print(f"[SAVE] Wrote {saved} track NPZ files to: {output_dir}")

    report = timing_stats.report()
    print(report)

    report_path = output_dir / "performance_report.txt"
    report_path.write_text(report)
    print(f"Performance report saved to: {report_path}")
    print(f"Processing complete. Data saved in: {output_dir}")


if __name__ == "__main__":
    main()
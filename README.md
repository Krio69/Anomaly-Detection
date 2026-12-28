# AAIC-149: AI-Powered Human Anomaly Detection

An AI-powered human anomaly detection pipeline developed during the Computer Engineering internship at **Almonds AI** (March 2026 – June 2026). The system processes CCTV streams or pre-recorded videos to track individuals, extract body poses, and classify abnormal behaviors in real time.

To ensure consistent performance without manual environment setup, the full stack (including GPU-accelerated MediaPipe and PyTorch) is containerized using **Docker**.

---

## Pipeline Overview

For every video frame, the system runs the following stages:

1. **Detection & Tracking (YOLOv8 + DeepSORT):** Detects people in the scene and assigns persistent Track IDs across frames.
2. **Pose Estimation (MediaPipe):** Extracts a 33-point skeletal structure (132-dimensional coordinate vector) per person, with automated zero-padding for occluded joints.
3. **Temporal Analysis (LSTM):** Evaluates a rolling 30-frame sequence window to model movement over time.
4. **Classification & Filtering:** Classifies behavior as *Normal* or *Abnormal* (Anomaly) and applies a 15-frame Temporal Majority Voting Filter to eliminate bounding-box flickering.

---

## Repository Structure

```text
AAIC-149-Anomaly-Detection/
├── MediaPipeSkeleton/          # MediaPipe pose estimation & tracking module
├── VideoAccessPipeline/        # Video ingestion, LSTM training & helper scripts
│   └── scripts/
│       ├── dataset.py
│       ├── extract_all.sh
│       ├── make_splits.py
│       ├── model.py
│       └── train_lstm.py
├── input/
│   └── videos/
│       └── unlabeled/
│           └── test2.mp4       # Place your test video here
├── .dockerignore
├── .gitignore
└── README.md
```

---

## Prerequisites

* **Docker Desktop** (Windows, macOS, or Linux) — [Download Docker](https://www.docker.com/products/docker-desktop/)
* **Git** — [Download Git](https://git-scm.com/downloads)
* *(Optional for GPU acceleration)* **NVIDIA Container Toolkit** — [Install Guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

---

## Getting Started

### 1. Clone the Repository

```bash
git clone [https://gitlab.almondsai.com/internship/Kripesh.git](https://gitlab.almondsai.com/internship/Kripesh.git)
cd Kripesh/AAIC-149-Anomaly-Detection
git checkout 2-implement-mediapipe
```

### 2. Add a Test Video

Create the input directory if it does not already exist, and place your test video inside it as `test2.mp4`:

* **Linux / macOS:**
  ```bash
  mkdir -p input/videos/unlabeled
  ```
* **Windows (PowerShell):**
  ```powershell
  New-Item -ItemType Directory -Force -Path "input/videos/unlabeled"
  ```

Target path: `input/videos/unlabeled/test2.mp4`

### 3. Build the Docker Image

Build the `mediapipe-gpu` image from the repository root (if not already available locally):

```bash
docker build -t mediapipe-gpu .
```

Verify the image exists:

```bash
docker images
```

---

## Usage (Run on a Test Video)

Run the pipeline inside Docker with your current directory mounted to `/app`:

* **Linux / macOS (Bash/Zsh):**
  ```bash
  docker run --rm -it \
    -v "$(pwd):/app" \
    -e HEADLESS=true \
    mediapipe-gpu \
    bash -c "python3 -m src.main --video_path /app/input/videos/unlabeled/test2.mp4"
  ```

* **Windows (PowerShell):**
  ```powershell
  docker run --rm -it `
    -v "${PWD}:/app" `
    -e HEADLESS=true `
    mediapipe-gpu `
    bash -c "python3 -m src.main --video_path /app/input/videos/unlabeled/test2.mp4"
  ```

* **Windows (Command Prompt - CMD):**
  ```cmd
  docker run --rm -it -v "%cd%:/app" -e HEADLESS=true mediapipe-gpu bash -c "python3 -m src.main --video_path /app/input/videos/unlabeled/test2.mp4"
  ```

### Command Flags

| Flag | Description |
| :--- | :--- |
| `--rm` | Automatically removes the container after execution completes. |
| `-it` | Allocates an interactive terminal for live logs. |
| `-v "$(pwd):/app"` | Mounts your local project directory into `/app` inside the container. |
| `-e HEADLESS=true` | Disables OpenCV GUI popups for server/headless execution. |
| `--video_path` | Path to the input `.mp4` video inside the container. |

---

## Expected Output

Once started, the container will initialize YOLOv8, DeepSORT, MediaPipe, and the LSTM classifier, logging progress frame by frame:

```text
Starting pipeline for: /app/input/videos/unlabeled/test2.mp4
Initializing MediaPipe Pose Estimator...
[Frame Processing State] Ingested 30 frames.
[Frame Processing State] Ingested 60 frames.
...
Pipeline execution completed successfully.
```

Generated logs, debug frames, and annotated outputs are saved under the local `output/` directory.

---

## Troubleshooting

* **`Video file not found`:** Confirm the command is executed from the project root and that the video exists at `input/videos/unlabeled/test2.mp4`.
* **`docker: command not found`:** Ensure Docker Desktop is installed and currently running.
* **GPU / Driver errors:** Confirm the NVIDIA Container Toolkit is installed, or run with a CPU-compatible image configuration.

---

## Authors & Acknowledgment

* **Author:** Kripesh Bhele (Computer Engineering Intern)
* **Host Organization:** Almonds AI
* **Supervisors:** Er. Reena Manandhar & Dr. Ramesh Marikhu (CEO, Almonds AI)

---

## Project Status

Internship deliverable completed for the March 2026 – June 2026 cycle.

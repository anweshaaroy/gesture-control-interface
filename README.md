<div align="center">

# 🖐️ Gesture Control Interface

**100% Offline, CPU-Only Vision-Based Human–Computer Interaction System with ML Classification, Adaptive One Euro Smoothing & ONNX Edge Export**

[![Python](https://img.shields.io/badge/Python-3.12.3-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.1.0-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-1.4.0-0097A7?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.32.0-005CED?style=flat-square&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![PyAutoGUI](https://img.shields.io/badge/PyAutoGUI-0.9.54-4B8BBE?style=flat-square)](https://pyautogui.readthedocs.io/)
[![Windows Audio](https://img.shields.io/badge/Windows_Audio-pycaw-0078D6?style=flat-square&logo=windows&logoColor=white)](https://github.com/AndreMiras/pycaw)
[![CPU Only](https://img.shields.io/badge/Inference-CPU_Only_Offline-10B981?style=flat-square)](#)

A real-time, touch-free desktop control system that translates webcam hand landmarks into OS-level pointer, click/drag, scroll, presentation swipe, and Windows master volume actions—backed by reproducible jitter, lighting, cross-validation, and ONNX edge benchmarks.

</div>

---

## 🌍 Overview

**Gesture Control Interface** bridges real-time computer vision and desktop Human–Computer Interaction (HCI) without requiring a GPU, paid APIs, or internet connectivity. Using **MediaPipe Hands (`HandLandmarker`)**, each frame extracts 21 3D hand landmarks, normalizes them into a **wrist-centered, palm-scaled 63D feature vector**, classifies postures via either a deterministic geometric baseline or a live **ONNX Runtime (`0.026 ms`) / scikit-learn** model with a `0.70` confidence fallback guard, stabilizes pointer trajectories using an **adaptive One Euro Filter + `10 px` deadzone**, renders a crisp **`960×720` resizable anti-aliased HUD**, and dispatches guarded OS actions through **PyAutoGUI** and **Windows Core Audio (`pycaw`)**.

---

## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| **Touch-Free Cursor Control** | Maps an ergonomic active bounding box (`100, 70 → 540, 380`) inside the `640×480` mirrored webcam frame to full-screen coordinates via `np.interp` with a `10 px` anti-jitter deadzone |
| **Pinch-to-Click with Hysteresis** | Separate activate (`< 25 px`) and release (`> 40 px`) thresholds eliminate click chatter; quick pinch triggers left-click (`0.45s` cooldown), while holding `>= 0.35s` engages drag-and-drop |
| **Two-Finger Vertical Scroll** | Smooth scrolling driven by `TWO_FINGER_SCROLL` vertical fingertip motion |
| **Dynamic Swipe Navigation** | Sliding-window FIFO `SwipeDetector` (`window_size=8`, displacement `>= 80 px`, velocity `>= 280 px/s`, `0.6s` cooldown) triggers `Left` / `Right` slide navigation |
| **Windows Master Volume Control** | Maps thumb–index pixel distance linearly to Windows system volume (`0%–100%`) via `pycaw` + `comtypes` with a live HUD level bar |
| **Live Rule vs. ONNX / ML Toggle** | Switch seamlessly between geometric `RuleGestureClassifier` and `MLGestureClassifier` (`models/gesture_model.onnx` primary, `.pkl` fallback, `0.70` confidence guard) using `[c]` |
| **Adaptive Signal Smoothing** | Cycle live between `OneEuroFilter`, `EMASmoother`, `SMASmoother`, and `RawPassThrough` using `[f]` |
| **Safety Guardrails** | `FIST` / `NO_HAND` safety pause releases any active drag and freezes clicks; `pyautogui.FAILSAFE = True` aborts cleanly if the cursor hits a screen corner |

---

## 🎮 Operating Modes & Controls

### Live Hotkeys (`src/main.py`)

| Key | Action |
| :--- | :--- |
| `1` / `2` / `3` / `4` | Switch mode: `MOUSE` / `SCROLL` / `VOLUME` / `PRESENTATION` |
| `m` | Cycle to next operating mode |
| `c` | Toggle classifier live between `Rule` and `ONNX` (`.onnx` / `.pkl` with `0.70` confidence fallback) |
| `f` | Cycle smoothing filter: `one_euro` → `ema` → `sma` → `raw` |
| `l` | Toggle raw MediaPipe hand skeleton overlay on/off |
| `q` | Clean exit (releases webcam, closes HUD, and releases any held mouse drag) |

### Supported Static & Dynamic Gestures

| Gesture | Hand Posture | Primary Action |
| :--- | :--- | :--- |
| **`FIST`** | All 5 fingers closed | Safety pause (freezes cursor/clicks, releases drag) |
| **`POINTING`** | Index finger extended | Smooth cursor movement (`MOUSE`) / scroll (`SCROLL`) |
| **`PINCH`** | Thumb + Index tip pinched | Quick pinch = left-click; hold `>= 0.35s` = drag-and-drop |
| **`TWO_FINGER_SCROLL`** | Index + Middle extended | Vertical scrolling |
| **`PRESENTATION_SELECT`** | Index + Middle + Ring extended | Presentation posture state |
| **`OPEN_PALM`** | All 5 fingers extended | Neutral tracking / swipe carrier |
| **`SWIPE_LEFT` / `SWIPE_RIGHT`** | Fast horizontal index motion (`PRESENTATION`) | Previous / Next presentation slide |

---

## 🏗️ Architecture Overview

```text
+-----------------------------------------------------------------------+
|                  Capture & Landmark Layer (CPU)                       |
|   Webcam (640x480 BGR) --> Mirror Flip --> MediaPipe HandLandmarker   |
|   Outputs: 21 Pixel Landmarks (cx, cy, cz) + 63D Normalized Vector    |
+-----------------------------------+-----------------------------------+
                                    |
          +-------------------------+-------------------------+
          v                                                   v
+-----------------------------------+   +-------------------------------+
|       Static Classification       |   |     Dynamic Temporal Track    |
|  RuleGestureClassifier (Hyster.)  |   |  SwipeDetector (8-frame FIFO) |
|  MLGestureClassifier (.pkl/.onnx) |   |  Displacement + Velocity Gate |
+-----------------+-----------------+   +---------------+---------------+
                  |                                     |
                  +------------------+------------------+
                                     v
+-----------------------------------------------------------------------+
|              Signal Smoothing & Safety Guardrails                     |
|   Raw / SMA(5) / EMA(0.28) / OneEuroFilter                            |
|   Active Bounding Box + Cooldowns + FIST Pause + PyAutoGUI FailSafe   |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                       OS Execution Layer                              |
|   PyAutoGUI (Cursor, Click, Drag, Scroll, Slide Keys)                 |
|   Windows Core Audio via pycaw + comtypes (Master Volume Scalar)      |
+-----------------------------------------------------------------------+
```

---

## 🧩 Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Runtime** | Python `3.12.3` (`venv/`) | 100% offline local execution on laptop CPU |
| **Vision & Tracking** | `opencv-python` (`5.1.0.95`), `mediapipe` (`1.4.0`) | Webcam capture, HUD rendering, and 21-landmark `HandLandmarker` inference |
| **Numerical & Data** | `numpy` (`2.5.5`), `pandas` (`3.1.2`) | 63D wrist-centered, palm-scaled normalization and benchmark aggregation |
| **OS Automation** | `PyAutoGUI` (`0.9.54`), `pycaw` (`20260927`), `comtypes` (`1.5.0`) | Mouse/keyboard dispatch and Windows Core Audio master volume control |
| **Machine Learning** | `scikit-learn` (`1.10.0`) | `RandomForestClassifier`, `MLPClassifier`, stratified splits & CV |
| **Visualization** | `matplotlib` (`3.11.2`), `seaborn` (`0.13.2`) | Confusion matrices, jitter-lag curves, ablation & ONNX charts |
| **Edge Deployment** | `skl2onnx` (`1.21.0`), `onnxruntime` (`1.32.0`) | Model serialization to `.onnx` and fast CPU edge inference |

---

## 🛠️ Prerequisites & Getting Started

### Prerequisites
- **OS:** Windows 10 / 11 (required for `pycaw` Core Audio volume control; mouse/keyboard/ML modules are cross-platform)
- **Hardware:** Integrated laptop webcam & CPU (no GPU required)
- **Software:** Python `3.12+`, Git, VS Code

### 1. Clone & Setup Virtual Environment

```powershell
git clone https://github.com/anweshaaroy/gesture-control-interface.git
cd gesture-control-interface

python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Live Application

```powershell
.\venv\Scripts\python.exe src\main.py
```

### 3. Optional: Collect Dataset, Train & Run Benchmarks

```powershell
# Collect 63D normalized landmarks (250 samples x 6 classes)
.\venv\Scripts\python.exe data\collect_landmarks.py --subject user_1 --samples 250 --countdown 5

# Train & compare RandomForest vs MLP
.\venv\Scripts\python.exe models\train_classifier.py

# Run Tier 3 research benchmarks
.\venv\Scripts\python.exe experiments\eval_metrics.py
.\venv\Scripts\python.exe experiments\jitter_benchmark.py
.\venv\Scripts\python.exe experiments\cross_user_eval.py
.\venv\Scripts\python.exe experiments\lighting_ablation.py --condition normal --frames 150

# Export sklearn model to ONNX & benchmark .pkl vs .onnx
.\venv\Scripts\python.exe models\export_onnx.py
```

---

## 📊 Measured Benchmark Results

All metrics and figures below come directly from saved CSV outputs in `results/`.

### 1. Classifier Comparison (`results/classifier_comparison.csv`)
Evaluated on a stratified 80/20 split (`1,200` train / `300` test samples across 6 gesture classes for `user_1`):

| Model | Accuracy | Macro-F1 | Train Time (s) | Single-Sample Latency (ms) |
| :--- | ---: | ---: | ---: | ---: |
| **RandomForest** (`n_estimators=200`) | **0.9967** (`99.67%`) | **0.9967** | `0.2404` | `25.3649` *(with `n_jobs=-1`)* |
| **MLP** (`StandardScaler` + `(128, 64)`) | `0.9767` (`97.67%`) | `0.9766` | `0.1050` | **`0.2417`** |

![Confusion Matrix Comparison](results/confusion_matrix.png)

---

### 2. Signal Smoothing: Jitter vs. Lag (`results/jitter_benchmark.csv`)
Benchmarked on a reproducible 30 Hz synthetic 2D trajectory (stationary hold with Gaussian jitter + sudden step jump + sinusoidal sweep):

| Filter | Stationary Std (px) | Step+3 Lag Error (px) | Sweep RMS Error (px) |
| :--- | ---: | ---: | ---: |
| `Raw` | `3.3914` | `5.5122` | `4.3353` |
| `SMA(5)` | `1.4443` | `78.8314` | `50.4107` |
| `EMA(0.28)` | `1.2535` | `106.3194` | `58.5170` |
| **`OneEuro`** (`min_cutoff=1.0, beta=0.007`) | **`1.0125`** | **`6.9857`** | `22.4066` |

![Jitter and Lag Benchmark](results/jitter_benchmark.png)

---

### 3. Held-Out Evaluation & Single-Sample CPU Latency (`results/eval_metrics.csv`)
Evaluated on `models/gesture_model.pkl` with single-thread inference (`n_jobs=1`) across `300` test samples:

| Test Samples | Accuracy | Macro-F1 | Mean Latency (ms) | Median Latency (ms) | p95 Latency (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `300` | `0.9967` | `0.9967` | `9.7909` | `8.7501` | `13.7723` |

![Evaluation Metrics](results/eval_metrics.png)

---

### 4. Lighting Robustness Ablation (`results/lighting_ablation.csv`)
Measured over `150` live webcam frames per condition using `HandTracker` + `MLGestureClassifier`:

| Condition | Frames | Detected Frames | Detection Rate (%) | Mean FPS | Mean Latency (ms) | Mean Confidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `normal` | `150` | `116` | `77.33%` | `60.72` | `16.468` | `0.5190` |
| `dim` | `150` | `90` | `60.00%` | `67.54` | `14.806` | `0.6106` |
| `backlit` | `150` | `97` | `64.67%` | `65.87` | `15.181` | `0.4971` |

![Lighting Ablation](results/lighting_ablation.png)

---

### 5. Cross-Validation Baseline (`results/cross_user_eval.csv`)
With `1` recorded subject (`user_1`), `cross_user_eval.py` executed a **Within-Subject 5-Fold StratifiedKFold** baseline (`300` test samples/fold):

| Model | Mean Accuracy | Std | Mean Macro-F1 | Std |
| :--- | ---: | ---: | ---: | ---: |
| **RandomForest** | **0.9993** (`99.93%`) | `0.0015` | **0.9993** (`99.93%`) | `0.0015` |
| **MLP** | `0.9947` (`99.47%`) | `0.0065` | `0.9946` (`99.46%`) | `0.0066` |

*(Adding `--subject user_2` via `data/collect_landmarks.py` automatically enables Leave-One-Subject-Out `LeaveOneGroupOut` evaluation.)*

![Within-Subject 5-Fold Evaluation](results/cross_user_eval.png)

---

### 6. ONNX Edge Export Benchmark (`results/onnx_benchmark.csv`)
Converted `models/gesture_model.pkl` via `skl2onnx` and benchmarked against `onnxruntime` (`CPUExecutionProvider`) on `300` test samples:

| Format | File Size | Mean Latency (ms) | Median Latency (ms) | p95 Latency (ms) | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `scikit-learn (.pkl)` | `774.43 KB` (`0.7563 MB`) | `9.7125` | `9.4915` | `11.5604` | `100.0%` |
| **`ONNX Runtime (.onnx)`** | **`269.84 KB`** (`0.2635 MB`) | **`0.0264`** | **`0.0221`** | **`0.0559`** | **`100.0%`** (`300/300`) |

- **Speedup:** **`367.72×` faster** single-sample CPU inference (`0.0264 ms` vs. `9.7125 ms`) and **`2.87×` smaller** model footprint with **`100.0%` prediction parity**.

![ONNX Export Benchmark](results/onnx_benchmark.png)

---

## 🔍 Honest Error Analysis & Limitations

1. **Borderline 2- vs. 3-Finger Confusion:** On the `300`-sample RandomForest test split, the single misclassification (`99.67%` accuracy) occurred between `PRESENTATION_SELECT` (`0.9800` recall) and `TWO_FINGER_SCROLL` (`0.9804` precision) due to slight ring-finger curl overlap.
2. **Within-Subject Scope:** Current CV metrics (`99.93%` RF / `99.47%` MLP) reflect single-subject (`user_1`) 5-fold CV; true cross-user generalization requires collecting additional `subject_id` cohorts for LOSO evaluation.
3. **Live Pose/Angle Generalization Gap:** Under unseen wrist tilts in live webcam tests, `MLGestureClassifier` showed lower confidence (`0.50`–`0.61`) and occasional `OPEN_PALM` → `PINCH` mispredictions because both postures share extended middle/ring/pinky fingers, whereas geometric `RuleGestureClassifier` remains invariant via explicit thumb–index pixel distance thresholds.
4. **Lighting Ablation Contrast:** Overhead ceiling lighting remained partially active during the initial `normal`, `dim`, and `backlit` captures, moderating contrast; even so, detection rate dropped measurably from `77.33%` (`normal`) to `60.00%` (`dim`) and `64.67%` (`backlit`).

---

## 🛡️ Privacy & Git Hygiene

- **No Webcam Photos Stored:** `results/` contains only aggregate CSV tables and matplotlib figures; `data/gestures.csv` stores anonymized 63D coordinate vectors only.
- **Excluded Artifacts:** `.gitignore` blocks `venv/`, `.env*`, `*.key`, `*.pem`, `*.pkl`, `*.onnx`, `*.task`, and `data/*.csv` so binary models, local datasets, and credentials are never committed to Git.

---

## 📁 Project Structure

```text
gesture-control-interface/
├── .gitignore                        # Blocks venv/, .env*, *.pkl, *.onnx, *.task, data/*.csv
├── README.md                         # Project documentation & verified benchmarks
├── requirements.txt                  # Minimum dependency specification
├── src/
│   ├── __init__.py
│   ├── hand_tracker.py               # MediaPipe HandLandmarker wrapper + 63D normalization
│   ├── gesture_classifier.py         # RuleGestureClassifier (hysteresis) + MLGestureClassifier
│   ├── smoother.py                   # Raw, SMA, EMA, and OneEuroFilter implementations
│   ├── actions.py                    # PyAutoGUI actions + Windows pycaw volume + failsafe
│   ├── dynamic_gestures.py           # Sliding-window FIFO SwipeDetector
│   └── main.py                       # Live webcam loop, active box, HUD, mode/filter toggles
├── data/
│   ├── .gitkeep
│   └── collect_landmarks.py          # Interactive 63D dataset recorder with subject_id
├── models/
│   ├── .gitkeep
│   ├── train_classifier.py           # RandomForest vs MLP training & comparison
│   └── export_onnx.py                # skl2onnx export & .pkl vs .onnx benchmark
├── experiments/
│   ├── .gitkeep
│   ├── eval_metrics.py               # Offline & optional webcam FPS/latency evaluation
│   ├── jitter_benchmark.py           # Raw vs SMA vs EMA vs OneEuro variance & lag benchmark
│   ├── lighting_ablation.py          # Normal vs dim vs backlit robustness benchmark
│   └── cross_user_eval.py            # LOSO / Within-Subject 5-Fold CV evaluation
├── results/                          # Generated benchmark CSVs & matplotlib/seaborn plots
└── demo/
    └── .gitkeep                      # Optional recorded demo GIF
```

---

## 🗺️ Future Enhancements

- **Multi-Subject LOSO Dataset:** Collect `user_2`–`user_5` landmark cohorts via `data/collect_landmarks.py` and re-run `experiments/cross_user_eval.py` for full Leave-One-Subject-Out generalization analysis.
- **Dual-Hand Mode Switching:** Use `HandTracker(max_hands=2)` to let a secondary hand posture switch between `MOUSE`, `SCROLL`, `VOLUME`, and `PRESENTATION` hands-free.
- **Angle-Augmented Training Data:** Record `OPEN_PALM` and `PINCH` across varied wrist roll/pitch angles to further raise live ML confidence above `0.70`.
- **Demo GIF Capture:** Record a lightweight `demo/demo.gif` showcasing live HUD modes, pinch-drag, swipe navigation, and volume control.

---

## 👤 Author

**Anwesha Roy**

- GitHub: [@anweshaaroy](https://github.com/anweshaaroy)
- Repository: [anweshaaroy/gesture-control-interface](https://github.com/anweshaaroy/gesture-control-interface)

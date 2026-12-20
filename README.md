# Gesture Control Interface

Real-time, touch-free Human-Computer Interaction (HCI) desktop system built for **100% offline, laptop CPU-only execution**. Combines OpenCV and MediaPipe 21-landmark hand tracking with rule-based and ML gesture classification, adaptive One Euro signal smoothing, temporal swipe detection, Windows Core Audio volume control, and ONNX Runtime edge export.

---

## Overview & Capabilities

- **Touch-Free Cursor Control:** Maps an ergonomic active bounding box in the `640×480` mirrored webcam frame to full-screen coordinates (`np.interp`).
- **Pinch-to-Click with Hysteresis & Drag-and-Drop:** Separate activate (`< 25 px`) and release (`> 40 px`) thresholds prevent click chatter; quick pinch triggers left-click (`0.45s` cooldown), while holding pinch `>= 0.35s` engages drag-and-drop.
- **Two-Finger Scroll:** Smooth vertical scrolling driven by `TWO_FINGER_SCROLL` motion.
- **Presentation Swipe Navigation:** Sliding-window FIFO `SwipeDetector` (`window_size=8`, displacement + velocity thresholds, `0.6s` cooldown) triggers `Left` / `Right` slide navigation.
- **Windows Master Volume Control:** Maps thumb–index distance directly to Windows system volume via `pycaw` + `comtypes`.
- **Dual Classifier Backends:** Toggle live between deterministic `RuleGestureClassifier` and trained `MLGestureClassifier` (`models/gesture_model.pkl`) with `[c]`.

---

## Architecture Pipeline

```mermaid
flowchart LR
    A["Webcam (640x480 BGR)"] --> B["Mirror Flip (cv2.flip)"]
    B --> C["MediaPipe HandLandmarker (21 Landmarks, CPU)"]
    C --> D["63D Wrist-Centered, Palm-Scaled Vector"]
    D --> E["Static Classifier (Rule-Based / RandomForest .pkl / ONNX)"]
    C --> F["Dynamic SwipeDetector (FIFO Window)"]
    E --> G["Signal Smoother (Raw / SMA / EMA / OneEuro)"]
    F --> G
    G --> H["Safety Guardrails (Active Box, Cooldown, Hysteresis, FIST Pause, FailSafe)"]
    H --> I["OS Actions (PyAutoGUI Mouse/Keys + Windows pycaw Volume)"]
```

---

## Tech Stack (100% Free, Offline, CPU-Only)

| Layer | Technology |
| --- | --- |
| **Runtime** | Python `3.12.3` (local `venv/`) |
| **Vision & Landmarks** | `opencv-python` (`5.1.0.95`), `mediapipe` (`1.4.0` Tasks API `HandLandmarker`) |
| **Numerics & Data** | `numpy` (`2.5.5`), `pandas` (`3.1.2`) |
| **OS & Audio Automation** | `PyAutoGUI` (`0.9.54`), `pycaw` (`20260927`), `comtypes` (`1.5.0`) |
| **ML & Visualization** | `scikit-learn` (`1.10.0`), `matplotlib` (`3.11.2`), `seaborn` (`0.13.2`) |
| **Edge Inference Export** | `skl2onnx` (`1.21.0`), `onnxruntime` (`1.32.0` `CPUExecutionProvider`) |

---

## Controls & Safety Guardrails

### Live Hotkeys (`src/main.py`)
| Key | Action |
| --- | --- |
| `1` / `2` / `3` / `4` | Switch mode: `MOUSE` / `SCROLL` / `VOLUME` / `PRESENTATION` |
| `m` | Cycle to next mode |
| `c` | Toggle classifier live between `Rule` and `ML` (`.pkl`) |
| `f` | Cycle smoothing filter: `one_euro` → `ema` → `sma` → `raw` |
| `q` | Cleanly exit (releases camera, windows, and any active mouse drag) |

### Safety Mechanisms
- **`FIST` / `NO_HAND` Safety Pause:** Immediately releases any held mouse drag and freezes cursor movement and clicks.
- **Pinch Hysteresis:** Prevents rapid double-click oscillation (`< 25 px` activate, `> 40 px` release).
- **PyAutoGUI FailSafe:** Moving the cursor to any screen corner triggers `FailSafeException` and safely releases mouse state.

---

## Setup & Reproduction

```powershell
# 1. Create & activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run the live desktop gesture interface
.\venv\Scripts\python.exe src\main.py

# 3. Collect your own 63D normalized landmark dataset (optional)
.\venv\Scripts\python.exe data\collect_landmarks.py --subject user_1 --samples 250 --countdown 5

# 4. Train & compare RandomForest vs MLP
.\venv\Scripts\python.exe models\train_classifier.py

# 5. Run research benchmarks & ablation studies
.\venv\Scripts\python.exe experiments\eval_metrics.py
.\venv\Scripts\python.exe experiments\jitter_benchmark.py
.\venv\Scripts\python.exe experiments\cross_user_eval.py
.\venv\Scripts\python.exe experiments\lighting_ablation.py --condition normal --frames 150

# 6. Export to ONNX & benchmark .pkl vs .onnx
.\venv\Scripts\python.exe models\export_onnx.py
```

---

## Measured Benchmark Results

All tables and figures below reflect actual measurements saved in `results/`.

### 1. Classifier Comparison (`results/classifier_comparison.csv`)
Evaluated on a stratified 80/20 split (`1,200` train / `300` test samples across 6 classes from `user_1`):

| Model | Accuracy | Macro-F1 | Train Time (s) | Single-Sample Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| **RandomForest** (`n_estimators=200`) | **0.9967** (`99.67%`) | **0.9967** | `0.2404` | `25.3649` *(with `n_jobs=-1`)* |
| **MLP** (`StandardScaler` + `(128, 64)`) | `0.9767` (`97.67%`) | `0.9766` | `0.1050` | **`0.2417`** |

![Confusion Matrix Comparison](results/confusion_matrix.png)

---

### 2. Signal Smoothing: Jitter vs. Lag (`results/jitter_benchmark.csv`)
Benchmarked on a reproducible 30 Hz synthetic 2D trajectory (stationary hold with Gaussian jitter + sudden step jump + sinusoidal sweep):

| Filter | Stationary Std (px) | Step+3 Lag Error (px) | Sweep RMS Error (px) |
| --- | ---: | ---: | ---: |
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
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `normal` | `150` | `116` | `77.33%` | `60.72` | `16.468` | `0.5190` |
| `dim` | `150` | `90` | `60.00%` | `67.54` | `14.806` | `0.6106` |
| `backlit` | `150` | `97` | `64.67%` | `65.87` | `15.181` | `0.4971` |

![Lighting Ablation](results/lighting_ablation.png)

---

### 5. Cross-Validation Baseline (`results/cross_user_eval.csv`)
Since `data/gestures.csv` currently contains `1` subject (`user_1`), `cross_user_eval.py` ran a **Within-Subject 5-Fold StratifiedKFold** baseline (`300` test samples/fold):

| Model | Mean Accuracy | Std | Mean Macro-F1 | Std |
| --- | ---: | ---: | ---: | ---: |
| **RandomForest** | **0.9993** (`99.93%`) | `0.0015` | **0.9993** (`99.93%`) | `0.0015` |
| **MLP** | `0.9947` (`99.47%`) | `0.0065` | `0.9946` (`99.46%`) | `0.0066` |

*(Re-running after recording `--subject user_2` automatically switches to Leave-One-Subject-Out `LeaveOneGroupOut` CV.)*

![Within-Subject 5-Fold Evaluation](results/cross_user_eval.png)

---

### 6. ONNX Edge Export Benchmark (`results/onnx_benchmark.csv`)
Exported `models/gesture_model.pkl` via `skl2onnx` and benchmarked against `onnxruntime` (`CPUExecutionProvider`) on `300` test samples:

| Format | File Size | Mean Latency (ms) | Median Latency (ms) | p95 Latency (ms) | Parity |
| --- | ---: | ---: | ---: | ---: | ---: |
| `scikit-learn (.pkl)` | `774.43 KB` (`0.7563 MB`) | `9.7125` | `9.4915` | `11.5604` | `100.0%` |
| **`ONNX Runtime (.onnx)`** | **`269.84 KB`** (`0.2635 MB`) | **`0.0264`** | **`0.0221`** | **`0.0559`** | **`100.0%`** (`300/300`) |

- **Speedup:** **`367.72×` faster** single-sample CPU inference (`0.0264 ms` vs `9.7125 ms`) and **`2.87×` smaller** serialized size with **`100.0%` prediction parity**.

![ONNX Export Benchmark](results/onnx_benchmark.png)

---

## Honest Error Analysis & Limitations

1. **Borderline 2- vs. 3-Finger Confusion:** On the `300`-sample RandomForest test split, the single error (`99.67%` accuracy) occurred between `PRESENTATION_SELECT` (`0.9800` recall) and `TWO_FINGER_SCROLL` (`0.9804` precision), where slight ring-finger curl makes 3-finger vs. 2-finger landmarks nearly collinear.
2. **Within-Subject Evaluation Scope:** Current CV metrics (`99.93%` RF / `99.47%` MLP) reflect `Within-Subject 5-Fold` on `user_1` (`1,500` samples). Multi-subject generalization requires collecting additional `--subject` IDs for true Leave-One-Subject-Out (LOSO) evaluation.
3. **Live Pose/Angle Generalization Gap:** Although offline held-out accuracy is `99.67%`, live webcam testing under unseen wrist tilts produced lower ML confidence (`0.50`–`0.61`) and occasional `OPEN_PALM` → `PINCH` mispredictions because both postures share extended middle/ring/pinky fingers. Geometric `RuleGestureClassifier` avoids this via explicit thumb–index pixel distance thresholds.
4. **Lighting Ablation Delta:** Overhead room lighting remained partially active during the initial `normal`, `dim`, and `backlit` captures, limiting extreme contrast; even so, hand detection rate dropped measurably from `77.33%` (`normal`) to `60.00%` (`dim`) and `64.67%` (`backlit`).

---

## Privacy & Git Hygiene

- **No Webcam Photos Stored:** `results/` contains only aggregate CSV tables and matplotlib charts; `data/gestures.csv` stores anonymized 63D coordinate vectors only.
- **Excluded Artifacts:** `.gitignore` excludes `venv/`, `.env*`, `*.key`, `*.pem`, `*.pkl`, `*.onnx`, `*.task`, and `data/*.csv` so binary models, local datasets, and credentials stay out of version control.

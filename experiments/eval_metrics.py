"""Evaluate gesture classifier accuracy, F1, and single-sample CPU latency."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

FEATURE_COLS: List[str] = [f"lm_{i}" for i in range(63)]


def benchmark_offline(data_path: Path, model_path: Path) -> Dict[str, float]:
    """Evaluate saved ``.pkl`` model on the stratified 20% held-out test split."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}")

    df = pd.read_csv(data_path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=str)

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    model = joblib.load(model_path)
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))

    # Warm-up
    model.predict(X_test[0:1])

    latencies_ms: List[float] = []
    for i in range(len(X_test)):
        t0 = time.perf_counter()
        model.predict(X_test[i : i + 1])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "test_samples": float(len(X_test)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "latency_mean_ms": float(np.mean(lat_arr)),
        "latency_median_ms": float(np.median(lat_arr)),
        "latency_p95_ms": float(np.percentile(lat_arr, 95)),
    }


def benchmark_webcam(n_frames: int, model_path: Path) -> Dict[str, float]:
    """Optionally benchmark live webcam MediaPipe + classifier FPS and latency."""
    import cv2

    from src.gesture_classifier import MLGestureClassifier
    from src.hand_tracker import HandTracker

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0) for live benchmark.")

    clf = MLGestureClassifier(model_path=model_path)
    capture_ms, mp_ms, clf_ms, total_ms = [], [], [], []

    with HandTracker(max_hands=1, model_complexity=0) as tracker:
        try:
            for _ in range(n_frames):
                t_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                t_cap = time.perf_counter()

                tracker.find_hands(frame, draw=False)
                vec = tracker.get_normalized_vector(hand_idx=0)
                t_mp = time.perf_counter()

                if vec is not None and clf.available:
                    clf.predict(vec)
                t_end = time.perf_counter()

                capture_ms.append((t_cap - t_start) * 1000.0)
                mp_ms.append((t_mp - t_cap) * 1000.0)
                clf_ms.append((t_end - t_mp) * 1000.0)
                total_ms.append((t_end - t_start) * 1000.0)
        finally:
            cap.release()

    if not total_ms:
        return {}

    mean_total = float(np.mean(total_ms))
    return {
        "webcam_frames": float(len(total_ms)),
        "webcam_fps": 1000.0 / max(mean_total, 1e-6),
        "capture_mean_ms": float(np.mean(capture_ms)),
        "mediapipe_mean_ms": float(np.mean(mp_ms)),
        "classify_mean_ms": float(np.mean(clf_ms)),
        "total_mean_ms": mean_total,
        "total_p95_ms": float(np.percentile(total_ms, 95)),
    }


def save_chart(offline: Dict[str, float], output_path: Path) -> None:
    """Save a 2-panel offline quality & latency summary chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    q_labels = ["Accuracy", "Macro-F1"]
    q_vals = [offline["accuracy"] * 100.0, offline["macro_f1"] * 100.0]
    bars1 = ax1.bar(q_labels, q_vals, color=["#2b7bba", "#38a169"], width=0.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Held-Out Test Performance")
    for b, v in zip(bars1, q_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.2f}%", ha="center")

    l_labels = ["Mean", "Median", "p95"]
    l_vals = [
        offline["latency_mean_ms"],
        offline["latency_median_ms"],
        offline["latency_p95_ms"],
    ]
    bars2 = ax2.bar(l_labels, l_vals, color=["#4c72b0", "#55a868", "#c44e52"], width=0.5)
    ax2.set_ylabel("Latency (ms / sample)")
    ax2.set_title("Single-Sample CPU Inference Latency")
    for b, v in zip(bars2, l_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(l_vals) * 0.02, f"{v:.3f} ms", ha="center")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate gesture classifier metrics and latency.")
    parser.add_argument("--data", type=Path, default=Path("data/gestures.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/gesture_model.pkl"))
    parser.add_argument("--csv-out", type=Path, default=Path("results/eval_metrics.csv"))
    parser.add_argument("--png-out", type=Path, default=Path("results/eval_metrics.png"))
    parser.add_argument(
        "--webcam-frames",
        type=int,
        default=0,
        help="Optional number of live webcam frames to benchmark MediaPipe + classifier FPS.",
    )
    args = parser.parse_args()

    offline = benchmark_offline(args.data, args.model)
    combined = dict(offline)
    if args.webcam_frames > 0:
        combined.update(benchmark_webcam(args.webcam_frames, args.model))

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([combined]).to_csv(args.csv_out, index=False)
    save_chart(offline, args.png_out)

    print("=== Evaluation Metrics ===")
    for k, v in combined.items():
        print(f"  {k:<20}: {v:.4f}")
    print(f"Saved CSV -> {args.csv_out}")
    print(f"Saved PNG -> {args.png_out}")


if __name__ == "__main__":
    main()

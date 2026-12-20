"""Evaluate hand tracking and classifier robustness across lighting conditions."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

CONDITIONS = ("normal", "dim", "backlit")


def plot_ablation(csv_path: Path, png_path: Path) -> None:
    """Generate a 2-panel comparison plot from ``results/lighting_ablation.csv``."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Ablation CSV not found at {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Ablation CSV is empty; record at least one condition first.")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    x = np.arange(len(df))
    bars1 = ax1.bar(x, df["detection_rate_pct"], color="#2b7bba", width=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(df["condition"])
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Hand Detection Rate (%)")
    ax1.set_title("Detection Rate by Lighting Condition")
    for b, v in zip(bars1, df["detection_rate_pct"]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center")

    bars2 = ax2.bar(x, df["mean_fps"], color="#38a169", width=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(df["condition"])
    ax2.set_ylabel("Mean FPS")
    ax2.set_title("Processing Speed by Lighting Condition")
    for b, v in zip(bars2, df["mean_fps"]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center")

    plt.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def run_condition(condition: str, n_frames: int) -> Dict[str, float | str]:
    """Capture ``n_frames`` from webcam under ``condition`` and measure robustness."""
    import cv2

    from src.gesture_classifier import MLGestureClassifier, RuleGestureClassifier
    from src.hand_tracker import HandTracker

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    ml_clf = MLGestureClassifier()
    rule_clf = RuleGestureClassifier()

    detected_count = 0
    total_frames = 0
    latencies_ms: List[float] = []
    confidences: List[float] = []

    with HandTracker(max_hands=1, model_complexity=0) as tracker:
        try:
            while total_frames < n_frames:
                ok, frame = cap.read()
                if not ok:
                    break

                t0 = time.perf_counter()
                frame = cv2.flip(frame, 1)
                tracker.find_hands(frame, draw=True)
                positions = tracker.get_positions(frame, hand_idx=0)

                label = "NO_HAND"
                if positions:
                    detected_count += 1
                    if ml_clf.available:
                        vec = tracker.get_normalized_vector(hand_idx=0)
                        label, conf = ml_clf.predict(vec)
                        confidences.append(conf)
                    else:
                        res = rule_clf.classify(positions, tracker.get_handedness(0))
                        label = res.label
                        confidences.append(1.0)

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)
                total_frames += 1

                det_pct = 100.0 * detected_count / max(total_frames, 1)
                cv2.putText(
                    frame,
                    f"Lighting: {condition} | Frame: {total_frames}/{n_frames}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Detected: {det_pct:.1f}% | Gesture: {label}",
                    (12, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    1,
                )
                cv2.imshow("Lighting Ablation (Press 'q' to stop early)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    mean_fps = 1000.0 / max(mean_lat, 1e-6)
    det_rate = 100.0 * detected_count / max(total_frames, 1)
    mean_conf = float(np.mean(confidences)) if confidences else 0.0

    return {
        "condition": condition,
        "frames": total_frames,
        "detected_frames": detected_count,
        "detection_rate_pct": round(det_rate, 2),
        "mean_fps": round(mean_fps, 2),
        "mean_latency_ms": round(mean_lat, 3),
        "mean_confidence": round(mean_conf, 4),
    }


def upsert_result(row: Dict[str, float | str], csv_path: Path) -> None:
    """Insert or update a condition row in ``csv_path``."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        df = pd.read_csv(csv_path)
        df = df[df["condition"] != row["condition"]]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    order = {c: i for i, c in enumerate(CONDITIONS)}
    df["_ord"] = df["condition"].map(lambda c: order.get(str(c), 99))
    df = df.sort_values("_ord").drop(columns=["_ord"])
    df.to_csv(csv_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lighting ablation benchmark (normal, dim, backlit).")
    parser.add_argument("--condition", choices=CONDITIONS, help="Lighting condition to record.")
    parser.add_argument("--frames", type=int, default=150, help="Frames to evaluate per condition.")
    parser.add_argument("--csv-out", type=Path, default=Path("results/lighting_ablation.csv"))
    parser.add_argument("--png-out", type=Path, default=Path("results/lighting_ablation.png"))
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Generate results/lighting_ablation.png from existing CSV without opening webcam.",
    )
    args = parser.parse_args()

    if args.plot_only:
        plot_ablation(args.csv_out, args.png_out)
        print(f"Saved PNG -> {args.png_out}")
        return

    if not args.condition:
        parser.error("Provide --condition {normal,dim,backlit} or --plot-only.")

    row = run_condition(args.condition, args.frames)
    upsert_result(row, args.csv_out)
    plot_ablation(args.csv_out, args.png_out)

    print("=== Lighting Ablation Result ===")
    for k, v in row.items():
        print(f"  {k:<20}: {v}")
    print(f"Saved CSV -> {args.csv_out}")
    print(f"Saved PNG -> {args.png_out}")


if __name__ == "__main__":
    main()

"""Export scikit-learn gesture model to ONNX and benchmark .pkl vs .onnx."""

from __future__ import annotations

import warnings

warnings.filterwarnings(
    "ignore",
    message=".*enable_iterative_imputer.*",
    category=UserWarning,
)

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.model_selection import train_test_split

FEATURE_COLS: List[str] = [f"lm_{i}" for i in range(63)]


def convert_to_onnx(model: Any, onnx_path: Path) -> None:
    """Convert a fitted scikit-learn estimator or pipeline to ONNX."""
    initial_type = [("float_input", FloatTensorType([None, 63]))]

    # Disable zipmap on classifier outputs so onnxruntime returns clean numpy arrays.
    options: Dict[Any, Dict[str, Any]] = {}
    if hasattr(model, "steps"):
        final_est = model.steps[-1][1]
        if hasattr(final_est, "predict_proba"):
            options[id(final_est)] = {"zipmap": False}
    elif hasattr(model, "predict_proba"):
        options[id(model)] = {"zipmap": False}

    onnx_model = convert_sklearn(
        model,
        initial_types=initial_type,
        options=options or None,
    )
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(onnx_model.SerializeToString())


def _measure_pkl_latency(model: Any, X_test: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1

    model.predict(X_test[0:1])
    preds: List[str] = []
    latencies_ms: List[float] = []

    for i in range(len(X_test)):
        sample = X_test[i : i + 1]
        t0 = time.perf_counter()
        pred = model.predict(sample)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        preds.append(str(pred))

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return np.asarray(preds, dtype=str), {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def _measure_onnx_latency(
    session: ort.InferenceSession, X_test: np.ndarray
) -> Tuple[np.ndarray, Dict[str, float]]:
    input_name = session.get_inputs()[0].name
    session.run(None, {input_name: X_test[0:1]})

    preds: List[str] = []
    latencies_ms: List[float] = []

    for i in range(len(X_test)):
        sample = X_test[i : i + 1]
        t0 = time.perf_counter()
        out = session.run(None, {input_name: sample})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        preds.append(str(out[0][0]))

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return np.asarray(preds, dtype=str), {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def save_benchmark_plot(df: pd.DataFrame, png_path: Path) -> None:
    """Save side-by-side latency and file size comparison bar charts."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    x = np.arange(len(df))
    width = 0.26
    ax1.bar(x - width, df["latency_mean_ms"], width, label="Mean (ms)")
    ax1.bar(x, df["latency_median_ms"], width, label="Median (ms)")
    ax1.bar(x + width, df["latency_p95_ms"], width, label="p95 (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df["format"])
    ax1.set_ylabel("Latency (ms / sample)")
    ax1.set_title("Single-Sample CPU Latency: .pkl vs .onnx")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    bars = ax2.bar(df["format"], df["file_size_kb"], color=["#4c72b0", "#38a169"], width=0.45)
    ax2.set_ylabel("File Size (KB)")
    ax2.set_title("Serialized Model Size Comparison")
    for b, v in zip(bars, df["file_size_kb"]):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(df["file_size_kb"]) * 0.02, f"{v:.1f} KB", ha="center")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def export_and_benchmark(
    pkl_path: Path,
    onnx_path: Path,
    data_path: Path,
    csv_out: Path,
    png_out: Path,
) -> None:
    """Export ``pkl_path`` to ``onnx_path`` and benchmark parity, size, and latency."""
    if not pkl_path.exists():
        raise FileNotFoundError(f"Model not found at {pkl_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    model = joblib.load(pkl_path)
    convert_to_onnx(model, onnx_path)

    df_data = pd.read_csv(data_path)
    X = df_data[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df_data["label"].to_numpy(dtype=str)
    _, X_test, _, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    pkl_preds, pkl_lat = _measure_pkl_latency(model, X_test)
    onnx_preds, onnx_lat = _measure_onnx_latency(session, X_test)

    parity_pct = float(np.mean(pkl_preds == onnx_preds) * 100.0)
    pkl_size_kb = pkl_path.stat().st_size / 1024.0
    onnx_size_kb = onnx_path.stat().st_size / 1024.0

    rows = [
        {
            "format": "scikit-learn (.pkl)",
            "file_size_kb": round(pkl_size_kb, 2),
            "file_size_mb": round(pkl_size_kb / 1024.0, 4),
            "latency_mean_ms": round(pkl_lat["mean_ms"], 4),
            "latency_median_ms": round(pkl_lat["median_ms"], 4),
            "latency_p95_ms": round(pkl_lat["p95_ms"], 4),
            "parity_pct": 100.0,
            "test_samples": len(X_test),
        },
        {
            "format": "ONNX Runtime (.onnx)",
            "file_size_kb": round(onnx_size_kb, 2),
            "file_size_mb": round(onnx_size_kb / 1024.0, 4),
            "latency_mean_ms": round(onnx_lat["mean_ms"], 4),
            "latency_median_ms": round(onnx_lat["median_ms"], 4),
            "latency_p95_ms": round(onnx_lat["p95_ms"], 4),
            "parity_pct": round(parity_pct, 4),
            "test_samples": len(X_test),
        },
    ]

    res_df = pd.DataFrame(rows)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(csv_out, index=False)
    save_benchmark_plot(res_df, png_out)

    speedup = pkl_lat["mean_ms"] / max(onnx_lat["mean_ms"], 1e-6)
    print("=== ONNX Export & Benchmark ===")
    print(res_df.to_string(index=False))
    print(f"\nPrediction Parity: {parity_pct:.2f}% ({int(np.sum(pkl_preds == onnx_preds))}/{len(X_test)})")
    print(f"Mean Latency Speedup (.pkl -> .onnx): {speedup:.2f}x")
    print(f"Saved ONNX -> {onnx_path}")
    print(f"Saved CSV  -> {csv_out}")
    print(f"Saved PNG  -> {png_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export sklearn model to ONNX and benchmark.")
    parser.add_argument("--pkl", type=Path, default=Path("models/gesture_model.pkl"))
    parser.add_argument("--onnx", type=Path, default=Path("models/gesture_model.onnx"))
    parser.add_argument("--data", type=Path, default=Path("data/gestures.csv"))
    parser.add_argument("--csv-out", type=Path, default=Path("results/onnx_benchmark.csv"))
    parser.add_argument("--png-out", type=Path, default=Path("results/onnx_benchmark.png"))
    args = parser.parse_args()

    export_and_benchmark(
        pkl_path=args.pkl,
        onnx_path=args.onnx,
        data_path=args.data,
        csv_out=args.csv_out,
        png_out=args.png_out,
    )


if __name__ == "__main__":
    main()

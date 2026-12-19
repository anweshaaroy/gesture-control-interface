"""Train and benchmark Random Forest vs MLP gesture classifiers on 63D landmarks."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS: List[str] = [f"lm_{i}" for i in range(63)]


def load_dataset(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load 63D normalized features and string labels from ``csv_path``."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [c for c in ["label", *FEATURE_COLS] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing expected columns: {missing[:5]}")

    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=str)
    return X, y


def benchmark_single_sample_latency_ms(model: Any, X_test: np.ndarray, n_iters: int = 300) -> float:
    """Measure average single-sample inference latency in milliseconds."""
    count = min(n_iters, len(X_test))
    if count == 0:
        return 0.0

    # Warm-up call
    model.predict(X_test[0:1])

    start = time.perf_counter()
    for i in range(count):
        model.predict(X_test[i : i + 1])
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / count


def save_confusion_matrices(
    cms: Dict[str, np.ndarray],
    class_names: List[str],
    output_path: Path,
) -> None:
    """Save side-by-side confusion matrix heatmaps for all evaluated models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(cms), figsize=(7 * len(cms), 6), squeeze=False)

    for idx, (name, cm) in enumerate(cms.items()):
        ax = axes[0][idx]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(f"{name} Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    csv_path: Path,
    model_output: Path,
    cm_output: Path,
    metrics_output: Path,
) -> None:
    """Train RandomForest and MLP classifiers, compare metrics, and save the best."""
    X, y = load_dataset(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )
    class_names = sorted(np.unique(y).tolist())

    candidates: Dict[str, Any] = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),
        "MLP": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        max_iter=400,
                        early_stopping=True,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    rows: List[Dict[str, Any]] = []
    cms: Dict[str, np.ndarray] = {}
    best_name = ""
    best_f1 = -1.0
    best_model: Any = None

    for name, clf in candidates.items():
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_time_s = time.perf_counter() - t0

        y_pred = clf.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        latency_ms = benchmark_single_sample_latency_ms(clf, X_test)

        print(f"\n=== {name} ===")
        print(f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f} | Latency: {latency_ms:.4f} ms/sample")
        print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

        cms[name] = confusion_matrix(y_test, y_pred, labels=class_names)
        rows.append(
            {
                "model": name,
                "accuracy": round(acc, 6),
                "macro_f1": round(macro_f1, 6),
                "latency_ms_per_sample": round(latency_ms, 6),
                "train_time_s": round(train_time_s, 4),
                "train_samples": len(X_train),
                "test_samples": len(X_test),
            }
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_name = name
            best_model = clf

    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(metrics_output, index=False)
    save_confusion_matrices(cms, class_names, cm_output)

    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_output)

    print(f"\nBest model: {best_name} (Macro-F1={best_f1:.4f}) -> saved to {model_output}")
    print(f"Metrics saved to {metrics_output}")
    print(f"Confusion matrix saved to {cm_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and compare Random Forest vs MLP gesture classifiers."
    )
    parser.add_argument("--data", type=Path, default=Path("data/gestures.csv"))
    parser.add_argument("--model-out", type=Path, default=Path("models/gesture_model.pkl"))
    parser.add_argument("--cm-out", type=Path, default=Path("results/confusion_matrix.png"))
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=Path("results/classifier_comparison.csv"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(
        csv_path=args.data,
        model_output=args.model_out,
        cm_output=args.cm_out,
        metrics_output=args.metrics_out,
    )

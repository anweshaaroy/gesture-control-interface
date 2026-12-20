"""Cross-user (LOSO) or within-subject 5-fold cross-validation evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

FEATURE_COLS: List[str] = [f"lm_{i}" for i in range(63)]


def _build_candidates() -> Dict[str, Any]:
    return {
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


def evaluate_cross_user(data_path: Path, csv_out: Path, png_out: Path) -> pd.DataFrame:
    """Run LOSO CV if >= 2 subjects exist, else fallback to Within-Subject 5-Fold CV."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=str)
    groups = df["subject_id"].to_numpy(dtype=str)
    unique_subjects = sorted(np.unique(groups).tolist())

    if len(unique_subjects) >= 2:
        eval_mode = "LOSO"
        splitter = LeaveOneGroupOut().split(X, y, groups)
        splits = [(groups[test_idx][0], train_idx, test_idx) for train_idx, test_idx in splitter]
    else:
        eval_mode = "Within-Subject 5-Fold"
        print(
            f"Note: Only 1 subject found ({unique_subjects[0]}). "
            "Running Within-Subject 5-Fold StratifiedKFold baseline. "
            "Record a second subject (`--subject user_2`) for true LOSO evaluation."
        )
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = [(f"fold_{i + 1}", tr, te) for i, (tr, te) in enumerate(skf.split(X, y))]

    rows: List[Dict[str, Any]] = []
    for fold_name, train_idx, test_idx in splits:
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        for model_name, clf in _build_candidates().items():
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            acc = float(accuracy_score(y_test, y_pred))
            macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
            rows.append(
                {
                    "eval_mode": eval_mode,
                    "fold": fold_name,
                    "model": model_name,
                    "accuracy": round(acc, 6),
                    "macro_f1": round(macro_f1, 6),
                    "test_samples": len(test_idx),
                }
            )

    res_df = pd.DataFrame(rows)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(csv_out, index=False)

    # Plot per-fold Accuracy & Macro-F1
    png_out.parent.mkdir(parents=True, exist_ok=True)
    folds = res_df["fold"].unique().tolist()
    models = res_df["model"].unique().tolist()
    x = np.arange(len(folds))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for idx, model_name in enumerate(models):
        sub = res_df[res_df["model"] == model_name]
        offset = (idx - 0.5) * width
        ax1.bar(x + offset, sub["accuracy"] * 100.0, width, label=model_name)
        ax2.bar(x + offset, sub["macro_f1"] * 100.0, width, label=model_name)

    ax1.set_xticks(x)
    ax1.set_xticklabels(folds, rotation=20)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title(f"{eval_mode}: Accuracy per Fold")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.set_xticks(x)
    ax2.set_xticklabels(folds, rotation=20)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Macro-F1 (%)")
    ax2.set_title(f"{eval_mode}: Macro-F1 per Fold")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(png_out, dpi=150)
    plt.close(fig)

    print(f"\n=== {eval_mode} Summary ===")
    summary = res_df.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"])
    print(summary)
    print(f"Saved CSV -> {csv_out}")
    print(f"Saved PNG -> {png_out}")
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-user (LOSO) / 5-Fold gesture evaluation.")
    parser.add_argument("--data", type=Path, default=Path("data/gestures.csv"))
    parser.add_argument("--csv-out", type=Path, default=Path("results/cross_user_eval.csv"))
    parser.add_argument("--png-out", type=Path, default=Path("results/cross_user_eval.png"))
    args = parser.parse_args()

    evaluate_cross_user(args.data, args.csv_out, args.png_out)


if __name__ == "__main__":
    main()

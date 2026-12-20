"""Benchmark Raw vs SMA vs EMA vs One Euro smoothing on a synthetic trajectory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.smoother import (
    BaseSmoother,
    EMASmoother,
    OneEuroFilter,
    RawPassThrough,
    SMASmoother,
)


def generate_trajectory(seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a 30 Hz synthetic 2D trajectory: stationary + step + sine sweep."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 30.0

    # 1. Stationary hold: 90 samples @ (300, 250)
    n_stat = 90
    gt_stat_x = np.full(n_stat, 300.0)
    gt_stat_y = np.full(n_stat, 250.0)
    noisy_stat_x = gt_stat_x + rng.normal(0.0, 4.0, size=n_stat)
    noisy_stat_y = gt_stat_y + rng.normal(0.0, 4.0, size=n_stat)

    # 2. Sudden step jump: 60 samples @ (620, 480)
    n_step = 60
    gt_step_x = np.full(n_step, 620.0)
    gt_step_y = np.full(n_step, 480.0)
    noisy_step_x = gt_step_x + rng.normal(0.0, 3.0, size=n_step)
    noisy_step_y = gt_step_y + rng.normal(0.0, 3.0, size=n_step)

    # 3. Sinusoidal sweep: 120 samples (4 seconds @ 30 Hz)
    n_sweep = 120
    t_sweep = np.arange(n_sweep) * dt
    gt_sweep_x = 620.0 + 180.0 * np.sin(2.0 * np.pi * 0.8 * t_sweep)
    gt_sweep_y = 480.0 + 120.0 * np.cos(2.0 * np.pi * 0.8 * t_sweep)
    noisy_sweep_x = gt_sweep_x + rng.normal(0.0, 3.0, size=n_sweep)
    noisy_sweep_y = gt_sweep_y + rng.normal(0.0, 3.0, size=n_sweep)

    gt = np.column_stack(
        [
            np.concatenate([gt_stat_x, gt_step_x, gt_sweep_x]),
            np.concatenate([gt_stat_y, gt_step_y, gt_sweep_y]),
        ]
    )
    noisy = np.column_stack(
        [
            np.concatenate([noisy_stat_x, noisy_step_x, noisy_sweep_x]),
            np.concatenate([noisy_stat_y, noisy_step_y, noisy_sweep_y]),
        ]
    )
    ts = np.arange(len(gt)) * dt
    return ts, gt, noisy, np.array([n_stat, n_step, n_sweep])


def run_benchmark(csv_out: Path, png_out: Path) -> None:
    """Run all 4 filters, compute jitter/lag/RMS metrics, and save CSV + plot."""
    ts, gt, noisy, _ = generate_trajectory(seed=42)

    filters: Dict[str, BaseSmoother] = {
        "Raw": RawPassThrough(),
        "SMA(5)": SMASmoother(window_size=5),
        "EMA(0.28)": EMASmoother(alpha=0.28),
        "OneEuro": OneEuroFilter(min_cutoff=1.0, beta=0.007, d_cutoff=1.0),
    }

    rows: List[Dict[str, float | str]] = []
    outputs: Dict[str, np.ndarray] = {}

    for name, flt in filters.items():
        flt.reset()
        out = np.array([flt.update(x, y, t) for (x, y), t in zip(noisy, ts)], dtype=np.float64)
        outputs[name] = out

        stat_std = float(np.mean(np.std(out[15:90], axis=0)))
        step3_err = float(np.linalg.norm(out[93] - gt[93]))
        sweep_rms = float(np.sqrt(np.mean(np.sum((out[160:] - gt[160:]) ** 2, axis=1))))

        rows.append(
            {
                "filter": name,
                "stationary_std_px": round(stat_std, 4),
                "step3_lag_err_px": round(step3_err, 4),
                "sweep_rms_err_px": round(sweep_rms, 4),
            }
        )

    df = pd.DataFrame(rows)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_out, index=False)

    # Save 2-panel comparison plot
    png_out.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5))

    ax1.plot(ts[80:210], gt[80:210, 0], "k--", linewidth=1.8, label="Ground Truth")
    for name, out in outputs.items():
        ax1.plot(ts[80:210], out[80:210, 0], linewidth=1.4, label=name)
    ax1.set_title("Step Response & Sinusoidal Sweep Tracking (X Coordinate @ 30 Hz)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("X (px)")
    ax1.legend(loc="upper left", ncol=3)
    ax1.grid(alpha=0.3)

    x_pos = np.arange(len(df))
    width = 0.28
    ax2.bar(x_pos - width, df["stationary_std_px"], width, label="Stationary Jitter Std (px)")
    ax2.bar(x_pos, df["step3_lag_err_px"], width, label="Step+3 Lag Error (px)")
    ax2.bar(x_pos + width, df["sweep_rms_err_px"], width, label="Sweep RMS Error (px)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(df["filter"])
    ax2.set_ylabel("Error / Std (px)")
    ax2.set_title("Jitter vs Lag Trade-off Across Smoothing Filters")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(png_out, dpi=150)
    plt.close(fig)

    print("=== Jitter & Lag Benchmark ===")
    print(df.to_string(index=False))
    print(f"Saved CSV -> {csv_out}")
    print(f"Saved PNG -> {png_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark smoothing filters on synthetic 30Hz motion.")
    parser.add_argument("--csv-out", type=Path, default=Path("results/jitter_benchmark.csv"))
    parser.add_argument("--png-out", type=Path, default=Path("results/jitter_benchmark.png"))
    args = parser.parse_args()
    run_benchmark(args.csv_out, args.png_out)


if __name__ == "__main__":
    main()

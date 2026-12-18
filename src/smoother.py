"""Signal smoothing filters for 2D cursor and landmark coordinates."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Deque, Optional, Tuple


class BaseSmoother:
    """Common interface for 2D coordinate smoothers."""

    def update(self, x: float, y: float, t: Optional[float] = None) -> Tuple[float, float]:
        """Filter a new ``(x, y)`` sample at timestamp ``t`` (seconds)."""
        raise NotImplementedError

    def reset(self) -> None:
        """Reset internal filter state."""
        raise NotImplementedError


class RawPassThrough(BaseSmoother):
    """Baseline pass-through filter that returns raw coordinates unchanged."""

    def update(self, x: float, y: float, t: Optional[float] = None) -> Tuple[float, float]:
        return float(x), float(y)

    def reset(self) -> None:
        return None


class SMASmoother(BaseSmoother):
    """Simple Moving Average (SMA) over a fixed sliding window."""

    def __init__(self, window_size: int = 5) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = window_size
        self._buffer: Deque[Tuple[float, float]] = deque(maxlen=window_size)

    def update(self, x: float, y: float, t: Optional[float] = None) -> Tuple[float, float]:
        self._buffer.append((float(x), float(y)))
        n = len(self._buffer)
        sx = sum(pt[0] for pt in self._buffer) / n
        sy = sum(pt[1] for pt in self._buffer) / n
        return sx, sy

    def reset(self) -> None:
        self._buffer.clear()


class EMASmoother(BaseSmoother):
    """Exponential Moving Average (EMA) with configurable smoothing factor ``alpha``."""

    def __init__(self, alpha: float = 0.28) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0.0, 1.0]")
        self.alpha = alpha
        self._prev_x: Optional[float] = None
        self._prev_y: Optional[float] = None

    def update(self, x: float, y: float, t: Optional[float] = None) -> Tuple[float, float]:
        fx, fy = float(x), float(y)
        if self._prev_x is None or self._prev_y is None:
            self._prev_x, self._prev_y = fx, fy
        else:
            inv = 1.0 - self.alpha
            self._prev_x = self.alpha * fx + inv * self._prev_x
            self._prev_y = self.alpha * fy + inv * self._prev_y
        return self._prev_x, self._prev_y

    def reset(self) -> None:
        self._prev_x = None
        self._prev_y = None


class OneEuroFilter(BaseSmoother):
    """Adaptive 1-Euro Filter for low-jitter slow motion and low-lag fast motion."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self._prev_t: Optional[float] = None
        self._prev_x: Optional[float] = None
        self._prev_y: Optional[float] = None
        self._prev_dx: float = 0.0
        self._prev_dy: float = 0.0

    @staticmethod
    def _smoothing_factor(t_e: float, cutoff: float) -> float:
        r = 2.0 * math.pi * cutoff * t_e
        return r / (r + 1.0)

    @staticmethod
    def _exp_smooth(alpha: float, value: float, prev_value: float) -> float:
        return alpha * value + (1.0 - alpha) * prev_value

    def update(self, x: float, y: float, t: Optional[float] = None) -> Tuple[float, float]:
        fx, fy = float(x), float(y)
        now = time.perf_counter() if t is None else float(t)

        if self._prev_t is None or self._prev_x is None or self._prev_y is None:
            self._prev_t = now
            self._prev_x = fx
            self._prev_y = fy
            self._prev_dx = 0.0
            self._prev_dy = 0.0
            return fx, fy

        dt = max(now - self._prev_t, 1e-6)
        a_d = self._smoothing_factor(dt, self.d_cutoff)

        dx = (fx - self._prev_x) / dt
        dy = (fy - self._prev_y) / dt
        dx_hat = self._exp_smooth(a_d, dx, self._prev_dx)
        dy_hat = self._exp_smooth(a_d, dy, self._prev_dy)

        cutoff_x = self.min_cutoff + self.beta * abs(dx_hat)
        cutoff_y = self.min_cutoff + self.beta * abs(dy_hat)

        a_x = self._smoothing_factor(dt, cutoff_x)
        a_y = self._smoothing_factor(dt, cutoff_y)

        x_hat = self._exp_smooth(a_x, fx, self._prev_x)
        y_hat = self._exp_smooth(a_y, fy, self._prev_y)

        self._prev_t = now
        self._prev_x = x_hat
        self._prev_y = y_hat
        self._prev_dx = dx_hat
        self._prev_dy = dy_hat
        return x_hat, y_hat

    def reset(self) -> None:
        self._prev_t = None
        self._prev_x = None
        self._prev_y = None
        self._prev_dx = 0.0
        self._prev_dy = 0.0


def create_smoother(name: str, **kwargs) -> BaseSmoother:
    """Instantiate a smoother by name: ``raw``, ``sma``, ``ema``, or ``one_euro``."""
    key = name.strip().lower()
    if key in ("raw", "passthrough"):
        return RawPassThrough()
    if key == "sma":
        return SMASmoother(**kwargs)
    if key == "ema":
        return EMASmoother(**kwargs)
    if key in ("one_euro", "oneeuro", "1euro"):
        return OneEuroFilter(**kwargs)
    raise ValueError(f"Unknown smoother '{name}'. Expected raw, sma, ema, or one_euro.")


if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(42)
    dt = 1.0 / 30.0

    # 60 noisy stationary samples around (100, 200), then a step jump to (300, 400).
    stationary_x = 100.0 + rng.normal(0.0, 4.0, size=60)
    stationary_y = 200.0 + rng.normal(0.0, 4.0, size=60)
    step_x = 300.0 + rng.normal(0.0, 1.5, size=20)
    step_y = 400.0 + rng.normal(0.0, 1.5, size=20)

    xs = np.concatenate([stationary_x, step_x])
    ys = np.concatenate([stationary_y, step_y])
    ts = np.arange(len(xs)) * dt

    filters = {
        "Raw": RawPassThrough(),
        "SMA(5)": SMASmoother(window_size=5),
        "EMA(0.28)": EMASmoother(alpha=0.28),
        "OneEuro": OneEuroFilter(min_cutoff=1.0, beta=0.007, d_cutoff=1.0),
    }

    print("Smoother Sanity Test (60 stationary + 20 step samples @ 30 Hz):")
    results = {}
    for label, flt in filters.items():
        out = np.array([flt.update(x, y, t) for x, y, t in zip(xs, ys, ts)])
        stat_std = float(np.mean(np.std(out[10:60], axis=0)))
        step_lag_err = float(np.linalg.norm(out[63] - np.array([300.0, 400.0])))
        results[label] = (stat_std, step_lag_err)
        print(f"  {label:<10} | stationary_std={stat_std:6.3f} px | step+3_err={step_lag_err:6.2f} px")

    assert results["OneEuro"][0] < results["Raw"][0], "OneEuro should reduce stationary jitter"
    print("ALL SMOOTHER CHECKS PASSED")

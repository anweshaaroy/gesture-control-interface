"""Dynamic temporal gesture detection (sliding-window FIFO swipe tracker)."""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Optional, Tuple


class SwipeDetector:
    """Sliding-window FIFO horizontal swipe detector on index fingertip ``(x, t)``.

    Detects ``SWIPE_LEFT`` and ``SWIPE_RIGHT`` when both net displacement and
    horizontal velocity exceed configured thresholds, subject to a cooldown.
    """

    def __init__(
        self,
        window_size: int = 8,
        min_displacement_px: float = 80.0,
        min_velocity_px_s: float = 280.0,
        cooldown_sec: float = 0.6,
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be >= 2")
        self.window_size = window_size
        self.min_displacement_px = min_displacement_px
        self.min_velocity_px_s = min_velocity_px_s
        self.cooldown_sec = cooldown_sec

        self._history: Deque[Tuple[float, float]] = deque(maxlen=window_size)
        self._last_trigger_time: float = -1e9

    def reset(self) -> None:
        """Clear the FIFO trajectory buffer."""
        self._history.clear()

    def update(self, x: float, t: Optional[float] = None) -> Optional[str]:
        """Push a new ``(x, t)`` sample and return ``'SWIPE_LEFT'``, ``'SWIPE_RIGHT'``, or ``None``."""
        now = time.perf_counter() if t is None else float(t)
        self._history.append((float(x), now))

        if len(self._history) < self.window_size:
            return None

        if now - self._last_trigger_time < self.cooldown_sec:
            return None

        x_start, t_start = self._history[0]
        x_end, t_end = self._history[-1]
        delta_x = x_end - x_start
        delta_t = t_end - t_start

        if delta_t <= 1e-6:
            return None

        velocity = delta_x / delta_t
        if abs(delta_x) >= self.min_displacement_px and abs(velocity) >= self.min_velocity_px_s:
            self._last_trigger_time = now
            self._history.clear()
            return "SWIPE_RIGHT" if delta_x > 0 else "SWIPE_LEFT"

        return None


if __name__ == "__main__":
    detector = SwipeDetector(
        window_size=8,
        min_displacement_px=80.0,
        min_velocity_px_s=280.0,
        cooldown_sec=0.6,
    )
    dt = 1.0 / 30.0  # 30 FPS

    # 1. Fast right swipe: +160px over 7 frames (~0.233s -> ~686 px/s)
    t0 = 10.0
    right_events = [
        detector.update(200.0 + i * (160.0 / 7.0), t=t0 + i * dt) for i in range(8)
    ]
    assert right_events[-1] == "SWIPE_RIGHT", f"Expected SWIPE_RIGHT, got {right_events}"

    # 2. Immediate follow-up within cooldown (< 0.6s) should be ignored
    cooldown_events = [
        detector.update(360.0 - i * (160.0 / 7.0), t=t0 + 0.30 + i * dt) for i in range(8)
    ]
    assert all(ev is None for ev in cooldown_events), f"Cooldown failed: {cooldown_events}"

    # 3. Fast left swipe after cooldown (>= 0.6s)
    detector.reset()
    t1 = t0 + 1.0
    left_events = [
        detector.update(400.0 - i * (160.0 / 7.0), t=t1 + i * dt) for i in range(8)
    ]
    assert left_events[-1] == "SWIPE_LEFT", f"Expected SWIPE_LEFT, got {left_events}"

    # 4. Slow drift: +120px over 8 frames at 1 FPS (~17 px/s < 280 px/s) -> ignored
    detector.reset()
    t2 = t1 + 2.0
    slow_events = [
        detector.update(200.0 + i * (120.0 / 7.0), t=t2 + i * 1.0) for i in range(8)
    ]
    assert all(ev is None for ev in slow_events), f"Slow drift should be ignored: {slow_events}"

    print("ALL SWIPE DETECTOR CHECKS PASSED")

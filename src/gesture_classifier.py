"""Rule-based baseline gesture classifier with pinch hysteresis."""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np

Landmark = Tuple[int, int, int, float]


@dataclass
class GestureResult:
    """Output of a single-frame gesture classification."""

    label: str
    pinch_distance: float
    fingers_up: List[int]
    palm_width: float


class RuleGestureClassifier:
    """Deterministic geometric gesture classifier using 21 pixel-space landmarks.

    Supports handedness-aware thumb orientation and pinch hysteresis
    (separate activate/release thresholds) to prevent click chatter.
    """

    _FINGER_TIPS = (8, 12, 16, 20)
    _FINGER_PIPS = (6, 10, 14, 18)

    def __init__(
        self,
        pinch_activate_px: float = 25.0,
        pinch_release_px: float = 40.0,
    ) -> None:
        if pinch_activate_px >= pinch_release_px:
            raise ValueError("pinch_activate_px must be strictly less than pinch_release_px")
        self.pinch_activate_px = pinch_activate_px
        self.pinch_release_px = pinch_release_px
        self._pinch_active: bool = False

    def reset(self) -> None:
        """Reset stateful hysteresis (e.g., when hand leaves the frame)."""
        self._pinch_active = False

    @staticmethod
    def _dist_2d(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _detect_fingers_up(
        self,
        coords: Dict[int, Tuple[int, int]],
        handedness: Optional[str] = None,
    ) -> List[int]:
        """Return ``[thumb, index, middle, ring, pinky]`` extension flags (0 or 1)."""
        # Thumb: compare tip(4) vs IP(3) relative to palm orientation & pinky MCP(17).
        thumb_tip = coords[4]
        thumb_ip = coords[3]
        index_mcp = coords[5]
        pinky_mcp = coords[17]

        # Geometric palm orientation works consistently on both mirrored and raw frames;
        # handedness provides an explicit tie-breaker if index/pinky MCP align vertically.
        if abs(index_mcp[0] - pinky_mcp[0]) > 5:
            thumb_is_left = index_mcp[0] < pinky_mcp[0]
            thumb_dir_ok = thumb_tip[0] < thumb_ip[0] if thumb_is_left else thumb_tip[0] > thumb_ip[0]
        elif handedness == "Right":
            thumb_dir_ok = thumb_tip[0] < thumb_ip[0]
        elif handedness == "Left":
            thumb_dir_ok = thumb_tip[0] > thumb_ip[0]
        else:
            thumb_dir_ok = self._dist_2d(thumb_tip, pinky_mcp) > self._dist_2d(thumb_ip, pinky_mcp)

        thumb_up = 1 if (
            thumb_dir_ok
            and self._dist_2d(thumb_tip, pinky_mcp) > self._dist_2d(thumb_ip, pinky_mcp) * 1.05
        ) else 0

        fingers = [thumb_up]
        for tip_id, pip_id in zip(self._FINGER_TIPS, self._FINGER_PIPS):
            fingers.append(1 if coords[tip_id][1] < coords[pip_id][1] else 0)
        return fingers

    def classify(
        self,
        positions: Sequence[Landmark],
        handedness: Optional[str] = None,
    ) -> GestureResult:
        """Classify a hand's 21 pixel landmarks into a baseline gesture label."""
        if not positions or len(positions) < 21:
            self._pinch_active = False
            return GestureResult(
                label="NO_HAND",
                pinch_distance=0.0,
                fingers_up=[0, 0, 0, 0, 0],
                palm_width=0.0,
            )

        coords: Dict[int, Tuple[int, int]] = {lm[0]: (lm[1], lm[2]) for lm in positions}
        pinch_dist = self._dist_2d(coords[4], coords[8])
        palm_width = self._dist_2d(coords[5], coords[17])
        fingers_up = self._detect_fingers_up(coords, handedness=handedness)

        # Hysteresis update for PINCH (do not trigger new pinch from a closed FIST)
        if self._pinch_active:
            if pinch_dist > self.pinch_release_px:
                self._pinch_active = False
        else:
            if pinch_dist < self.pinch_activate_px and fingers_up != [0, 0, 0, 0, 0]:
                self._pinch_active = True

        non_thumb = fingers_up[1:]

        if self._pinch_active:
            label = "PINCH"
        elif fingers_up == [0, 0, 0, 0, 0]:
            label = "FIST"
        elif non_thumb == [1, 0, 0, 0]:
            label = "POINTING"
        elif non_thumb == [1, 1, 0, 0]:
            label = "TWO_FINGER_SCROLL"
        elif non_thumb == [1, 1, 1, 0]:
            label = "PRESENTATION_SELECT"
        elif non_thumb == [1, 1, 1, 1]:
            label = "OPEN_PALM"
        else:
            label = "UNKNOWN"

        return GestureResult(
            label=label,
            pinch_distance=pinch_dist,
            fingers_up=fingers_up,
            palm_width=palm_width,
        )


_DEFAULT_ML_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "gesture_model.pkl"
_DEFAULT_ONNX_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "gesture_model.onnx"


class MLGestureClassifier:
    """ONNX Runtime (.onnx) / scikit-learn (.pkl) gesture classifier on 63D vectors."""

    def __init__(self, model_path: Optional[str | Path] = None) -> None:
        self._explicit_path = Path(model_path) if model_path is not None else None
        self.model_path = self._explicit_path or _DEFAULT_ONNX_MODEL_PATH
        self._model: Any = None
        self._ort_session: Any = None
        self._ort_input_name: str = ""
        self.backend: str = "none"
        self.available: bool = False
        self._load_model()

    def _try_load_onnx(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self._ort_session = session
            self._ort_input_name = session.get_inputs()[0].name
            self.model_path = path
            self.backend = "onnx"
            self.available = True
            return True
        except Exception:
            self._ort_session = None
            return False

    def _try_load_pkl(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            model = joblib.load(path)
            if hasattr(model, "n_jobs"):
                model.n_jobs = 1
            self._model = model
            self.model_path = path
            self.backend = "pkl"
            self.available = True
            return True
        except Exception:
            self._model = None
            return False

    def _load_model(self) -> None:
        if self._explicit_path is not None:
            if self._explicit_path.suffix.lower() == ".onnx":
                self._try_load_onnx(self._explicit_path)
            else:
                self._try_load_pkl(self._explicit_path)
            return

        # Default: prefer fast ONNX Runtime (0.026 ms), fall back to .pkl
        if not self._try_load_onnx(_DEFAULT_ONNX_MODEL_PATH):
            self._try_load_pkl(_DEFAULT_ML_MODEL_PATH)

    def predict(self, vec_63: Optional[np.ndarray]) -> Tuple[str, float]:
        """Predict ``(label, confidence)`` from a 63D normalized landmark vector."""
        if vec_63 is None:
            return "NO_HAND", 0.0
        if not self.available:
            return "UNKNOWN", 0.0

        features = np.asarray(vec_63, dtype=np.float32).reshape(1, -1)

        if self.backend == "onnx" and self._ort_session is not None:
            out = self._ort_session.run(None, {self._ort_input_name: features})
            label = str(out[0][0])
            conf = float(np.max(out[1][0])) if len(out) > 1 else 1.0
            return label, conf

        if self._model is not None:
            if hasattr(self._model, "predict_proba"):
                probs = self._model.predict_proba(features)[0]
                best_idx = int(np.argmax(probs))
                label = str(self._model.classes_[best_idx])
                return label, float(probs[best_idx])
            label = str(self._model.predict(features)[0])
            return label, 1.0

        return "UNKNOWN", 0.0


if __name__ == "__main__":
    import cv2

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from src.hand_tracker import HandTracker

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    classifier = RuleGestureClassifier(pinch_activate_px=25.0, pinch_release_px=40.0)
    prev_time = time.perf_counter()

    with HandTracker(max_hands=1, model_complexity=0) as tracker:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                tracker.find_hands(frame, draw=True)

                positions = tracker.get_positions(frame, hand_idx=0)
                handedness = tracker.get_handedness(hand_idx=0)
                res = classifier.classify(positions, handedness=handedness)

                now = time.perf_counter()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now

                cv2.putText(
                    frame,
                    f"Gesture: {res.label} | FPS: {fps:.1f}",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Pinch: {res.pinch_distance:.1f}px | Fingers: {res.fingers_up}",
                    (12, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    1,
                )

                cv2.imshow("Gesture Classifier Preview (Press 'q' to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

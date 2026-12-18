"""Hand tracking and 63D landmark normalization wrapper using MediaPipe Tasks."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

_DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


class HandTracker:
    """Real-time MediaPipe HandLandmarker wrapper with 63D feature normalization.

    Supports single- and dual-hand tracking on CPU and exposes pixel-space
    landmarks as well as wrist-centered, palm-scaled 63D vectors for ML.
    """

    def __init__(
        self,
        max_hands: int = 2,
        model_complexity: int = 0,
        detection_con: float = 0.6,
        track_con: float = 0.5,
        model_path: Optional[str | Path] = None,
        auto_download: bool = True,
    ) -> None:
        self.max_hands = max_hands
        self.model_complexity = model_complexity
        self.detection_con = detection_con
        self.track_con = track_con
        self.model_path = Path(model_path) if model_path is not None else _DEFAULT_MODEL_PATH

        if not self.model_path.exists():
            if auto_download:
                self.model_path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(_DEFAULT_MODEL_URL, self.model_path)
            else:
                raise FileNotFoundError(
                    f"MediaPipe hand landmarker model not found at {self.model_path}. "
                    "Download hand_landmarker.task or pass auto_download=True."
                )

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.model_path),
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.detection_con,
            min_hand_presence_confidence=self.detection_con,
            min_tracking_confidence=self.track_con,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._results: Optional[vision.hand_landmarker.HandLandmarkerResult] = None
        self._last_timestamp_ms: int = 0

        self._landmark_spec = vision.drawing_utils.DrawingSpec(
            color=(0, 255, 0), thickness=2, circle_radius=3
        )
        self._connection_spec = vision.drawing_utils.DrawingSpec(
            color=(255, 255, 255), thickness=2, circle_radius=2
        )

    def find_hands(self, frame: np.ndarray, draw: bool = True) -> np.ndarray:
        """Detect hands in a BGR frame and optionally draw 21 landmarks.

        Args:
            frame: Input BGR image from OpenCV.
            draw: Whether to draw hand landmarks and connections onto ``frame``.

        Returns:
            The input ``frame`` (annotated in-place when ``draw=True``).
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        ts_ms = int(time.perf_counter() * 1000)
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms

        self._results = self._landmarker.detect_for_video(mp_image, ts_ms)

        if draw and self._results and self._results.hand_landmarks:
            for hand_lms in self._results.hand_landmarks:
                vision.drawing_utils.draw_landmarks(
                    frame,
                    hand_lms,
                    vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    self._landmark_spec,
                    self._connection_spec,
                )

        return frame

    def num_hands(self) -> int:
        """Return the number of hands detected in the most recent frame."""
        if not self._results or not self._results.hand_landmarks:
            return 0
        return len(self._results.hand_landmarks)

    def get_handedness(self, hand_idx: int = 0) -> Optional[str]:
        """Return 'Left' or 'Right' for the specified hand, or None if absent."""
        if (
            not self._results
            or not self._results.handedness
            or hand_idx < 0
            or hand_idx >= len(self._results.handedness)
        ):
            return None
        categories = self._results.handedness[hand_idx]
        return categories[0].category_name if categories else None

    def get_positions(
        self, frame: np.ndarray, hand_idx: int = 0
    ) -> List[Tuple[int, int, int, float]]:
        """Return pixel-space ``(id, cx, cy, cz)`` landmarks for ``hand_idx``.

        ``cx`` and ``cy`` are integer pixel coordinates in ``frame``; ``cz`` is
        MediaPipe's relative depth coordinate. Returns an empty list if the
        requested hand is not present.
        """
        if (
            not self._results
            or not self._results.hand_landmarks
            or hand_idx < 0
            or hand_idx >= len(self._results.hand_landmarks)
        ):
            return []

        height, width = frame.shape[:2]
        landmarks = self._results.hand_landmarks[hand_idx]
        return [
            (idx, int(lm.x * width), int(lm.y * height), float(lm.z))
            for idx, lm in enumerate(landmarks)
        ]

    def get_normalized_vector(self, hand_idx: int = 0) -> Optional[np.ndarray]:
        """Return a wrist-centered, palm-scaled 63D feature vector (float32).

        Translation invariance is achieved by subtracting landmark 0 (wrist),
        and scale invariance by dividing by the Euclidean distance from wrist
        (landmark 0) to the middle finger MCP (landmark 9).
        """
        if (
            not self._results
            or not self._results.hand_landmarks
            or hand_idx < 0
            or hand_idx >= len(self._results.hand_landmarks)
        ):
            return None

        coords = np.array(
            [[lm.x, lm.y, lm.z] for lm in self._results.hand_landmarks[hand_idx]],
            dtype=np.float32,
        )
        centered = coords - coords[0]

        palm_scale = float(np.linalg.norm(centered[9]))
        if palm_scale < 1e-6:
            max_norm = float(np.max(np.linalg.norm(centered, axis=1)))
            palm_scale = max_norm if max_norm >= 1e-6 else 1.0

        normalized = centered / palm_scale
        return normalized.reshape(63)

    def close(self) -> None:
        """Release underlying MediaPipe HandLandmarker resources."""
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    prev_time = time.perf_counter()
    with HandTracker(max_hands=2, model_complexity=0) as tracker:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                tracker.find_hands(frame, draw=True)

                positions = tracker.get_positions(frame, hand_idx=0)
                norm_vec = tracker.get_normalized_vector(hand_idx=0)

                now = time.perf_counter()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now

                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f} | Hands: {tracker.num_hands()}",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                if positions and norm_vec is not None:
                    cv2.putText(
                        frame,
                        f"LM0: ({positions[0][1]}, {positions[0][2]}) | Vec63 norm: {np.linalg.norm(norm_vec):.2f}",
                        (12, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 0),
                        1,
                    )

                cv2.imshow("HandTracker Self-Test (Press 'q' to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

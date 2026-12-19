"""Interactive webcam landmark dataset collector for Tier 2 ML training."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.hand_tracker import HandTracker

TARGET_CLASSES: Tuple[str, ...] = (
    "FIST",
    "POINTING",
    "PINCH",
    "TWO_FINGER_SCROLL",
    "PRESENTATION_SELECT",
    "OPEN_PALM",
)

FEATURE_COLUMNS: List[str] = [f"lm_{i}" for i in range(63)]
CSV_HEADER: List[str] = ["label", "subject_id", *FEATURE_COLUMNS]


def save_samples(rows: Sequence[Sequence[object]], output_path: Path, append: bool = True) -> int:
    """Write or append collected landmark rows to ``output_path`` CSV."""
    if not rows:
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = output_path.exists() and output_path.stat().st_size > 0
    mode = "a" if (append and file_exists) else "w"
    write_header = mode == "w"

    with output_path.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(CSV_HEADER)
        writer.writerows(rows)

    return len(rows)


def _draw_collector_hud(
    frame: np.ndarray,
    gesture: str,
    class_idx: int,
    total_classes: int,
    collected: int,
    target: int,
    subject_id: str,
    countdown_left: float,
    paused: bool,
    hand_detected: bool,
) -> None:
    """Render collection progress, countdown, and keyboard controls onto ``frame``."""
    h, w = frame.shape[:2]

    cv2.putText(
        frame,
        f"Class [{class_idx + 1}/{total_classes}]: {gesture}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        f"Subject: {subject_id} | Samples: {collected}/{target}",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 0),
        2,
    )

    # Progress bar
    bar_x, bar_y, bar_w, bar_h = 12, 72, w - 24, 14
    ratio = min(max(collected / max(target, 1), 0.0), 1.0)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
    cv2.rectangle(
        frame,
        (bar_x + 1, bar_y + 1),
        (bar_x + 1 + int((bar_w - 2) * ratio), bar_y + bar_h - 1),
        (0, 255, 0),
        -1,
    )

    if paused:
        cv2.putText(
            frame,
            "PAUSED (Press SPACE to resume)",
            (int(w * 0.14), int(h * 0.52)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.80,
            (0, 165, 255),
            2,
        )
    elif countdown_left > 0.0:
        cv2.putText(
            frame,
            f"Get ready: {int(np.ceil(countdown_left))}",
            (int(w * 0.30), int(h * 0.52)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 255),
            3,
        )
    elif not hand_detected:
        cv2.putText(
            frame,
            "Show hand to record...",
            (int(w * 0.24), int(h * 0.52)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.80,
            (0, 100, 255),
            2,
        )

    cv2.putText(
        frame,
        "Keys: [SPACE] Pause/Resume | [s] Skip Class | [q] Quit & Save",
        (12, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (220, 220, 220),
        1,
    )


def collect(
    subject_id: str,
    samples_per_class: int,
    output_path: Path,
    countdown_sec: float = 3.0,
    append: bool = True,
) -> None:
    """Run interactive webcam landmark collection for all target gesture classes."""
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    collected_rows: List[List[object]] = []
    quit_requested = False

    with HandTracker(max_hands=1, model_complexity=0) as tracker:
        try:
            for idx, gesture in enumerate(TARGET_CLASSES):
                if quit_requested:
                    break

                class_count = 0
                paused = False
                countdown_end = time.perf_counter() + countdown_sec
                pause_started: float | None = None

                while class_count < samples_per_class:
                    ok, frame = cap.read()
                    if not ok:
                        quit_requested = True
                        break

                    frame = cv2.flip(frame, 1)
                    tracker.find_hands(frame, draw=True)
                    vec = tracker.get_normalized_vector(hand_idx=0)
                    hand_detected = vec is not None

                    now = time.perf_counter()
                    countdown_left = max(0.0, countdown_end - now) if not paused else max(0.0, countdown_end - (pause_started or now))

                    if not paused and countdown_left <= 0.0 and vec is not None:
                        collected_rows.append([gesture, subject_id, *[float(v) for v in vec]])
                        class_count += 1

                    _draw_collector_hud(
                        frame=frame,
                        gesture=gesture,
                        class_idx=idx,
                        total_classes=len(TARGET_CLASSES),
                        collected=class_count,
                        target=samples_per_class,
                        subject_id=subject_id,
                        countdown_left=countdown_left,
                        paused=paused,
                        hand_detected=hand_detected,
                    )

                    cv2.imshow("Collect Landmarks (Press 'q' to quit & save)", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        quit_requested = True
                        break
                    elif key == ord("s"):
                        break
                    elif key == ord(" "):
                        if not paused:
                            paused = True
                            pause_started = now
                        else:
                            paused = False
                            if pause_started is not None:
                                countdown_end += now - pause_started
                            pause_started = None
        finally:
            cap.release()
            cv2.destroyAllWindows()

    saved = save_samples(collected_rows, output_path, append=append)
    print(f"Saved {saved} samples for subject '{subject_id}' to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect normalized 63D hand landmark vectors into a CSV dataset."
    )
    parser.add_argument("--subject", default="user_1", help="Subject ID for LOSO evaluation.")
    parser.add_argument("--samples", type=int, default=250, help="Samples to collect per class.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/gestures.csv"),
        help="Output CSV path (appends if file already exists).",
    )
    parser.add_argument(
        "--countdown",
        type=float,
        default=3.0,
        help="Countdown seconds before recording each class.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output CSV instead of appending.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    collect(
        subject_id=args.subject,
        samples_per_class=args.samples,
        output_path=args.output,
        countdown_sec=args.countdown,
        append=not args.overwrite,
    )

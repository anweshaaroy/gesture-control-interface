"""Main real-time webcam loop for the Gesture Control Interface."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pyautogui

if __package__ is None or __package__ == "":
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from src.actions import ActionExecutor
from src.dynamic_gestures import SwipeDetector
from src.gesture_classifier import MLGestureClassifier, RuleGestureClassifier
from src.hand_tracker import HandTracker
from src.smoother import create_smoother

MODES = ("MOUSE", "SCROLL", "VOLUME", "PRESENTATION")
SMOOTHER_NAMES = ("one_euro", "ema", "sma", "raw")

FRAME_W, FRAME_H = 640, 480
BOX_X1, BOX_Y1 = 100, 70
BOX_X2, BOX_Y2 = 540, 380

DRAG_HOLD_SEC = 0.35
SWIPE_BANNER_SEC = 1.0


def _draw_hud(
    frame: np.ndarray,
    mode: str,
    smoother_name: str,
    classifier_tag: str,
    gesture: str,
    pinch_dist: float,
    fps: float,
    is_dragging: bool,
    volume_scalar: Optional[float],
    swipe_banner: Optional[str] = None,
) -> None:
    """Draw active bounding box, mode/gesture status, and controls on ``frame``."""
    box_color = (0, 165, 255) if gesture == "FIST" else (0, 255, 0)
    cv2.rectangle(frame, (BOX_X1, BOX_Y1), (BOX_X2, BOX_Y2), box_color, 2)

    status_color = (0, 140, 255) if gesture in ("FIST", "NO_HAND") else (0, 255, 0)
    drag_tag = " [DRAG]" if is_dragging else ""
    cv2.putText(
        frame,
        f"Mode: {mode} | Gesture: {gesture}{drag_tag}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        status_color,
        2,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | {classifier_tag} | {smoother_name} | Pinch: {pinch_dist:.1f}px",
        (12, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 0),
        1,
    )

    if mode == "VOLUME" and volume_scalar is not None:
        pct = int(round(volume_scalar * 100))
        bar_x, bar_y, bar_w, bar_h = 24, 100, 24, 240
        fill_h = int(bar_h * volume_scalar)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 2)
        cv2.rectangle(
            frame,
            (bar_x + 2, bar_y + bar_h - fill_h),
            (bar_x + bar_w - 2, bar_y + bar_h - 2),
            (0, 255, 0),
            -1,
        )
        cv2.putText(
            frame,
            f"{pct}%",
            (bar_x - 4, bar_y + bar_h + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    if swipe_banner:
        cv2.putText(
            frame,
            swipe_banner,
            (int(FRAME_W * 0.34), 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 255),
            2,
        )

    cv2.putText(
        frame,
        "Keys: [1-4] Mode | [m] Mode | [c] Clf | [f] Filter | [q] Quit",
        (12, FRAME_H - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 220, 220),
        1,
    )


def main() -> None:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    mode_idx = 0
    smoother_idx = 0
    smoother = create_smoother(SMOOTHER_NAMES[smoother_idx])
    classifier = RuleGestureClassifier(pinch_activate_px=25.0, pinch_release_px=40.0)
    ml_classifier = MLGestureClassifier()
    use_ml = False
    actions = ActionExecutor(click_cooldown=0.45, slide_cooldown=0.80)
    swipe_detector = SwipeDetector(window_size=8, min_displacement_px=80.0, min_velocity_px_s=280.0, cooldown_sec=0.6)

    pinch_start_time: Optional[float] = None
    drag_engaged = False
    prev_scroll_y: Optional[float] = None
    last_volume_scalar: Optional[float] = None
    last_swipe_event: Optional[str] = None
    last_swipe_time: float = 0.0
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
                handedness = tracker.get_handedness(hand_idx=0)
                res = classifier.classify(positions, handedness=handedness)

                now = time.perf_counter()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now

                mode = MODES[mode_idx]
                if use_ml and ml_classifier.available and positions:
                    vec_63 = tracker.get_normalized_vector(hand_idx=0)
                    gesture, ml_conf = ml_classifier.predict(vec_63)
                    classifier_tag = f"ML ({ml_conf:.2f})"
                else:
                    gesture = res.label
                    classifier_tag = "Rule"

                if gesture in ("NO_HAND", "FIST"):
                    actions.release_all()
                    smoother.reset()
                    swipe_detector.reset()
                    pinch_start_time = None
                    drag_engaged = False
                    prev_scroll_y = None
                else:
                    # Index tip (8)
                    ix, iy = positions[8][1], positions[8][2]

                    if mode == "MOUSE":
                        raw_sx = float(np.interp(ix, [BOX_X1, BOX_X2], [0, actions.screen_width - 1]))
                        raw_sy = float(np.interp(iy, [BOX_Y1, BOX_Y2], [0, actions.screen_height - 1]))
                        sx, sy = smoother.update(raw_sx, raw_sy, t=now)

                        if gesture == "PINCH":
                            prev_scroll_y = None
                            if pinch_start_time is None:
                                pinch_start_time = now
                                drag_engaged = False
                            elif now - pinch_start_time >= DRAG_HOLD_SEC:
                                drag_engaged = True
                                actions.set_drag(True)
                            actions.move_cursor(sx, sy)
                        else:
                            if pinch_start_time is not None:
                                if drag_engaged:
                                    actions.set_drag(False)
                                else:
                                    actions.left_click()
                                pinch_start_time = None
                                drag_engaged = False

                            if gesture == "POINTING":
                                prev_scroll_y = None
                                actions.move_cursor(sx, sy)
                            elif gesture == "TWO_FINGER_SCROLL":
                                if prev_scroll_y is not None:
                                    actions.scroll(prev_scroll_y - iy)
                                prev_scroll_y = float(iy)
                            else:
                                prev_scroll_y = None

                    elif mode == "SCROLL":
                        actions.release_all()
                        pinch_start_time = None
                        drag_engaged = False
                        if gesture in ("POINTING", "TWO_FINGER_SCROLL"):
                            if prev_scroll_y is not None:
                                actions.scroll(prev_scroll_y - iy)
                            prev_scroll_y = float(iy)
                        else:
                            prev_scroll_y = None

                    elif mode == "VOLUME":
                        actions.release_all()
                        pinch_start_time = None
                        drag_engaged = False
                        prev_scroll_y = None
                        last_volume_scalar = actions.set_volume_from_distance(res.pinch_distance)

                    elif mode == "PRESENTATION":
                        actions.release_all()
                        pinch_start_time = None
                        drag_engaged = False
                        prev_scroll_y = None
                        swipe_event = swipe_detector.update(ix, t=now)
                        if swipe_event == "SWIPE_RIGHT":
                            actions.next_slide()
                            last_swipe_event = swipe_event
                            last_swipe_time = now
                        elif swipe_event == "SWIPE_LEFT":
                            actions.prev_slide()
                            last_swipe_event = swipe_event
                            last_swipe_time = now

                swipe_banner = (
                    last_swipe_event
                    if last_swipe_event and (now - last_swipe_time <= SWIPE_BANNER_SEC)
                    else None
                )
                _draw_hud(
                    frame=frame,
                    mode=mode,
                    smoother_name=SMOOTHER_NAMES[smoother_idx],
                    classifier_tag=classifier_tag,
                    gesture=gesture,
                    pinch_dist=res.pinch_distance,
                    fps=fps,
                    is_dragging=actions.is_dragging,
                    volume_scalar=last_volume_scalar,
                    swipe_banner=swipe_banner,
                )

                cv2.imshow("Gesture Control Interface (Press 'q' to quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                    mode_idx = int(chr(key)) - 1
                    actions.release_all()
                    smoother.reset()
                    swipe_detector.reset()
                elif key == ord("m"):
                    mode_idx = (mode_idx + 1) % len(MODES)
                    actions.release_all()
                    smoother.reset()
                    swipe_detector.reset()
                elif key == ord("c"):
                    if ml_classifier.available:
                        use_ml = not use_ml
                elif key == ord("f"):
                    smoother_idx = (smoother_idx + 1) % len(SMOOTHER_NAMES)
                    smoother = create_smoother(SMOOTHER_NAMES[smoother_idx])

        except pyautogui.FailSafeException:
            print("PyAutoGUI FailSafe triggered (cursor moved to screen corner). Exiting safely.")
        finally:
            actions.release_all()
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

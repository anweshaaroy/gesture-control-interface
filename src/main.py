"""Main real-time webcam loop for the Gesture Control Interface."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional, Tuple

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
from src.smoother import OneEuroFilter, create_smoother

MODES = ("MOUSE", "SCROLL", "VOLUME", "PRESENTATION")
SMOOTHER_NAMES = ("one_euro", "ema", "sma", "raw")

FRAME_W, FRAME_H = 640, 480
DISPLAY_W, DISPLAY_H = 960, 720
WINDOW_NAME = "Gesture Control Interface (Press 'q' to quit)"
BOX_X1, BOX_Y1 = 100, 70
BOX_X2, BOX_Y2 = 540, 380

DRAG_HOLD_SEC = 0.35
SWIPE_BANNER_SEC = 1.0
MIN_ML_CONFIDENCE = 0.70


def _darken_strip(frame: np.ndarray, y1: int, y2: int, alpha: float = 0.55) -> None:
    """Apply a semi-transparent dark backdrop to a horizontal HUD strip."""
    roi = frame[y1:y2, :]
    roi[:] = (roi.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)


def _draw_pointer_overlay(
    frame: np.ndarray,
    mode: str,
    pinch_dist: float,
    cursor_pt: Optional[Tuple[int, int]],
    thumb_pt: Optional[Tuple[int, int]],
    gesture: str,
    is_dragging: bool,
    sx: float,
    sy: float,
) -> None:
    """Draw anti-aliased fingertip target dot and contextual pinch indicator."""
    if cursor_pt is None or gesture not in ("POINTING", "PINCH", "FIST"):
        if mode != "VOLUME" or cursor_pt is None:
            return

    ix, iy = int(cursor_pt[0] * sx), int(cursor_pt[1] * sy)

    show_pinch_line = (
        thumb_pt is not None
        and (mode == "VOLUME" or gesture == "PINCH" or is_dragging or pinch_dist < 60.0)
    )
    if show_pinch_line and thumb_pt is not None:
        tx, ty = int(thumb_pt[0] * sx), int(thumb_pt[1] * sy)
        if is_dragging:
            pinch_color = (0, 140, 255)
        elif gesture == "PINCH":
            pinch_color = (0, 255, 0)
        else:
            pinch_color = (255, 220, 100)

        cv2.line(frame, (tx, ty), (ix, iy), pinch_color, 2, cv2.LINE_AA)
        mx, my = (tx + ix) // 2, (ty + iy) // 2
        ring_r = 10 if gesture == "PINCH" else 6
        cv2.circle(frame, (mx, my), ring_r, pinch_color, 2, cv2.LINE_AA)

    if is_dragging:
        dot_color = (0, 140, 255)
    elif gesture == "PINCH":
        dot_color = (0, 255, 0)
    elif gesture == "FIST":
        dot_color = (0, 165, 255)
    else:
        dot_color = (0, 255, 255)

    cv2.circle(frame, (ix, iy), 14, dot_color, 2, cv2.LINE_AA)
    cv2.circle(frame, (ix, iy), 5, dot_color, -1, cv2.LINE_AA)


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
    cursor_pt: Optional[Tuple[int, int]] = None,
    thumb_pt: Optional[Tuple[int, int]] = None,
) -> None:
    """Draw active bounding box, mode/gesture status, and controls on ``frame``."""
    h, w = frame.shape[:2]
    sx, sy = w / FRAME_W, h / FRAME_H

    _draw_pointer_overlay(
        frame=frame,
        mode=mode,
        pinch_dist=pinch_dist,
        cursor_pt=cursor_pt,
        thumb_pt=thumb_pt,
        gesture=gesture,
        is_dragging=is_dragging,
        sx=sx,
        sy=sy,
    )

    _darken_strip(frame, 0, int(74 * sy), alpha=0.60)
    _darken_strip(frame, h - int(34 * sy), h, alpha=0.60)

    box_color = (0, 165, 255) if gesture == "FIST" else (0, 255, 0)
    cv2.rectangle(
        frame,
        (int(BOX_X1 * sx), int(BOX_Y1 * sy)),
        (int(BOX_X2 * sx), int(BOX_Y2 * sy)),
        box_color,
        2,
    )

    status_color = (0, 140, 255) if gesture in ("FIST", "NO_HAND") else (0, 255, 0)
    drag_tag = " [DRAG]" if is_dragging else ""
    cv2.putText(
        frame,
        f"Mode: {mode} | Gesture: {gesture}{drag_tag}",
        (18, int(28 * sy)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        status_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | {classifier_tag} | {smoother_name} | Pinch: {pinch_dist:.1f}px",
        (18, int(58 * sy)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 0),
        1,
        cv2.LINE_AA,
    )

    if mode == "VOLUME" and volume_scalar is not None:
        pct = int(round(volume_scalar * 100))
        bar_x, bar_y, bar_w, bar_h = int(28 * sx), int(105 * sy), int(26 * sx), int(240 * sy)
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
            (bar_x - 4, bar_y + bar_h + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    if swipe_banner:
        cv2.putText(
            frame,
            swipe_banner,
            (int(w * 0.36), int(105 * sy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.05,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        "Keys: [1-4] Mode | [m] Mode | [c] Clf | [f] Filter | [l] Skel | [q] Quit",
        (18, h - int(12 * sy)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )


def main() -> None:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_W, DISPLAY_H)

    mode_idx = 0
    smoother_idx = 0
    show_landmarks = True
    smoother = create_smoother(SMOOTHER_NAMES[smoother_idx])
    hud_index_smoother = OneEuroFilter(min_cutoff=0.35, beta=0.005, d_cutoff=1.0)
    hud_thumb_smoother = OneEuroFilter(min_cutoff=0.35, beta=0.005, d_cutoff=1.0)
    classifier = RuleGestureClassifier(pinch_activate_px=25.0, pinch_release_px=40.0)
    ml_classifier = MLGestureClassifier()
    use_ml = False
    actions = ActionExecutor(click_cooldown=0.45, slide_cooldown=0.80)
    swipe_detector = SwipeDetector(window_size=8, min_displacement_px=80.0, min_velocity_px_s=280.0, cooldown_sec=0.6)

    pinch_start_time: Optional[float] = None
    drag_engaged = False
    prev_scroll_y: Optional[float] = None
    last_cursor_xy: Optional[Tuple[float, float]] = None
    last_hud_cursor: Optional[Tuple[int, int]] = None
    last_volume_scalar: Optional[float] = None
    last_swipe_event: Optional[str] = None
    last_swipe_time: float = 0.0
    prev_time = time.perf_counter()
    smooth_fps = 30.0

    with HandTracker(max_hands=2, model_complexity=0) as tracker:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                tracker.find_hands(frame, draw=show_landmarks)

                positions = tracker.get_positions(frame, hand_idx=0)
                handedness = tracker.get_handedness(hand_idx=0)
                res = classifier.classify(positions, handedness=handedness)

                now = time.perf_counter()
                inst_fps = 1.0 / max(now - prev_time, 1e-6)
                smooth_fps = 0.9 * smooth_fps + 0.1 * inst_fps
                prev_time = now

                mode = MODES[mode_idx]
                if use_ml and ml_classifier.available and positions:
                    vec_63 = tracker.get_normalized_vector(hand_idx=0)
                    ml_label, ml_conf = ml_classifier.predict(vec_63)
                    tag_prefix = ml_classifier.backend.upper()
                    if ml_conf >= MIN_ML_CONFIDENCE:
                        gesture = ml_label
                        classifier_tag = f"{tag_prefix} ({ml_conf:.2f})"
                    else:
                        gesture = res.label
                        classifier_tag = f"{tag_prefix}->Rule ({ml_conf:.2f})"
                else:
                    gesture = res.label
                    classifier_tag = "Rule"

                if gesture in ("NO_HAND", "FIST"):
                    actions.release_all()
                    smoother.reset()
                    swipe_detector.reset()
                    last_cursor_xy = None
                    if gesture == "NO_HAND":
                        hud_index_smoother.reset()
                        hud_thumb_smoother.reset()
                        last_hud_cursor = None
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
                        if last_cursor_xy is not None and np.hypot(sx - last_cursor_xy[0], sy - last_cursor_xy[1]) < 10.0:
                            sx, sy = last_cursor_xy
                        else:
                            last_cursor_xy = (sx, sy)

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
                display_frame = cv2.resize(frame, (DISPLAY_W, DISPLAY_H), interpolation=cv2.INTER_LINEAR)
                if positions:
                    h_ix, h_iy = hud_index_smoother.update(positions[8][1], positions[8][2], t=now)
                    h_tx, h_ty = hud_thumb_smoother.update(positions[4][1], positions[4][2], t=now)
                    cand_pt = (int(round(h_ix)), int(round(h_iy)))
                    if last_hud_cursor is not None and np.hypot(cand_pt[0] - last_hud_cursor[0], cand_pt[1] - last_hud_cursor[1]) < 4.0:
                        cursor_pt = last_hud_cursor
                    else:
                        cursor_pt = cand_pt
                        last_hud_cursor = cand_pt
                    thumb_pt = (int(round(h_tx)), int(round(h_ty)))
                else:
                    cursor_pt = None
                    thumb_pt = None
                _draw_hud(
                    frame=display_frame,
                    mode=mode,
                    smoother_name=SMOOTHER_NAMES[smoother_idx],
                    classifier_tag=classifier_tag,
                    gesture=gesture,
                    pinch_dist=res.pinch_distance,
                    fps=smooth_fps,
                    is_dragging=actions.is_dragging,
                    volume_scalar=last_volume_scalar,
                    swipe_banner=swipe_banner,
                    cursor_pt=cursor_pt,
                    thumb_pt=thumb_pt,
                )

                cv2.imshow(WINDOW_NAME, display_frame)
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
                elif key == ord("l"):
                    show_landmarks = not show_landmarks

        except pyautogui.FailSafeException:
            print("PyAutoGUI FailSafe triggered (cursor moved to screen corner). Exiting safely.")
        finally:
            actions.release_all()
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

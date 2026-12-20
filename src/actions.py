"""OS-level action executor (PyAutoGUI mouse/keys + Windows pycaw audio)."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pyautogui


class ActionExecutor:
    """Executes desktop pointer, click, drag, scroll, slide, and volume actions.

    Enforces ``pyautogui.FAILSAFE = True``, click/slide cooldowns, and safe
    drag-state tracking so exiting or pausing never leaves the mouse pressed.
    """

    def __init__(
        self,
        click_cooldown: float = 0.45,
        slide_cooldown: float = 0.80,
        scroll_scale: float = 3.0,
    ) -> None:
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0

        self.click_cooldown = click_cooldown
        self.slide_cooldown = slide_cooldown
        self.scroll_scale = scroll_scale

        self.screen_width, self.screen_height = pyautogui.size()
        self._last_click_time: float = 0.0
        self._last_slide_time: float = 0.0
        self._is_dragging: bool = False

        self._volume = None
        self.audio_available: bool = False
        self._init_audio()

    def _init_audio(self) -> None:
        """Initialize Windows Core Audio master volume endpoint via pycaw."""
        try:
            import comtypes
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            try:
                comtypes.CoInitialize()
            except Exception:
                pass

            devices = AudioUtilities.GetSpeakers()
            if hasattr(devices, "EndpointVolume"):
                self._volume = devices.EndpointVolume
            elif hasattr(devices, "Activate"):
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                self._volume = interface.QueryInterface(IAudioEndpointVolume)

            self.audio_available = self._volume is not None
        except Exception:
            self._volume = None
            self.audio_available = False

    @property
    def is_dragging(self) -> bool:
        """Return whether the left mouse button is currently held down."""
        return self._is_dragging

    def move_cursor(self, x: float, y: float) -> None:
        """Move the OS cursor to clamped screen coordinates ``(x, y)``."""
        cx = int(np.clip(x, 0, self.screen_width - 1))
        cy = int(np.clip(y, 0, self.screen_height - 1))
        pyautogui.moveTo(cx, cy, _pause=False)

    def left_click(self) -> bool:
        """Perform a left click if the click cooldown has elapsed."""
        now = time.perf_counter()
        if now - self._last_click_time < self.click_cooldown:
            return False
        pyautogui.click(_pause=False)
        self._last_click_time = now
        return True

    def set_drag(self, should_drag: bool) -> None:
        """Hold or release the left mouse button for drag-and-drop."""
        if should_drag and not self._is_dragging:
            pyautogui.mouseDown(_pause=False)
            self._is_dragging = True
        elif not should_drag and self._is_dragging:
            try:
                pyautogui.mouseUp(_pause=False)
            except pyautogui.FailSafeException:
                pass
            finally:
                self._is_dragging = False

    def scroll(self, delta_y: float) -> None:
        """Scroll vertically based on ``delta_y`` (positive = up, negative = down)."""
        amount = int(round(delta_y * self.scroll_scale))
        if amount != 0:
            pyautogui.scroll(amount, _pause=False)

    def next_slide(self) -> bool:
        """Send Right Arrow key for next slide if slide cooldown has elapsed."""
        now = time.perf_counter()
        if now - self._last_slide_time < self.slide_cooldown:
            return False
        pyautogui.press("right", _pause=False)
        self._last_slide_time = now
        return True

    def prev_slide(self) -> bool:
        """Send Left Arrow key for previous slide if slide cooldown has elapsed."""
        now = time.perf_counter()
        if now - self._last_slide_time < self.slide_cooldown:
            return False
        pyautogui.press("left", _pause=False)
        self._last_slide_time = now
        return True

    def set_volume_from_distance(
        self,
        dist_px: float,
        min_d: float = 25.0,
        max_d: float = 180.0,
    ) -> Optional[float]:
        """Map thumb-index distance (px) to Windows master volume [0.0, 1.0]."""
        scalar = float(np.interp(dist_px, [min_d, max_d], [0.0, 1.0]))
        scalar = float(np.clip(scalar, 0.0, 1.0))
        if self.audio_available and self._volume is not None:
            try:
                self._volume.SetMasterVolumeLevelScalar(scalar, None)
                return scalar
            except Exception:
                return None
        return None

    def release_all(self) -> None:
        """Release any held mouse buttons safely."""
        try:
            self.set_drag(False)
        except pyautogui.FailSafeException:
            self._is_dragging = False

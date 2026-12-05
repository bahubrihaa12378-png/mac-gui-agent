from dataclasses import dataclass
from typing import Tuple
import mss
import pyautogui
from PIL import Image


@dataclass
class CaptureResult:
    image: Image.Image           # Resized RGB image for the VLM
    raw_size: Tuple[int, int]    # Physical Retina pixels (w, h)
    model_size: Tuple[int, int]  # Resized image dimensions (w, h)
    logical_size: Tuple[int, int]  # macOS logical points for pyautogui (w, h)
    retina_scale: float          # Usually 2.0 on Retina displays

    def model_px_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """Convert (x, y) in resized model image pixels to pyautogui logical points."""
        mw, mh = self.model_size
        lw, lh = self.logical_size
        sx = int(round((x / mw) * lw))
        sy = int(round((y / mh) * lh))
        return self._clamp(sx, sy)

    def normalized_to_screen(
        self, x: float, y: float, scale: float = 1000.0
    ) -> Tuple[int, int]:
        """Convert normalized coordinates (e.g. 0-1000) to pyautogui logical points."""
        lw, lh = self.logical_size
        sx = int(round((x / scale) * lw))
        sy = int(round((y / scale) * lh))
        return self._clamp(sx, sy)

    def _clamp(self, x: int, y: int) -> Tuple[int, int]:
        lw, lh = self.logical_size
        return max(0, min(x, lw - 1)), max(0, min(y, lh - 1))


class ScreenCapture:
    def __init__(self, max_width: int = 1280, monitor_index: int = 1):
        self.max_width = max_width
        self.monitor_index = monitor_index
        self.sct = mss.mss()

    def capture(self) -> CaptureResult:
        monitor = self.sct.monitors[self.monitor_index]
        sct_img = self.sct.grab(monitor)

        # Convert BGRA raw buffer directly to RGB PIL Image in memory
        raw_img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
        raw_w, raw_h = raw_img.size

        logical_w, logical_h = pyautogui.size()
        retina_scale = raw_w / logical_w

        # Downscale while preserving aspect ratio
        if raw_w > self.max_width:
            ratio = self.max_width / raw_w
            model_w = self.max_width
            model_h = int(round(raw_h * ratio))
            model_img = raw_img.resize((model_w, model_h), Image.Resampling.LANCZOS)
        else:
            model_img = raw_img
            model_w, model_h = raw_w, raw_h

        return CaptureResult(
            image=model_img,
            raw_size=(raw_w, raw_h),
            model_size=(model_w, model_h),
            logical_size=(logical_w, logical_h),
            retina_scale=retina_scale,
        )
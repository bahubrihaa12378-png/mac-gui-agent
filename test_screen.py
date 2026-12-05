import time
import pyautogui
from PIL import ImageDraw
from screen import ScreenCapture


def main():
    capturer = ScreenCapture(max_width=960)

    print("Move your mouse over a recognizable icon or button within 3 seconds...")
    time.sleep(3)

    cursor_x, cursor_y = pyautogui.position()

    t0 = time.perf_counter()
    cap = capturer.capture()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"Captured in {elapsed_ms:.1f} ms")
    print(f"Physical (Retina): {cap.raw_size}")
    print(f"Logical (PyAutoGUI): {cap.logical_size}")
    print(f"Model (Resized): {cap.model_size} | Retina scale: {cap.retina_scale:.2f}x")
    print(f"Actual cursor (logical): ({cursor_x}, {cursor_y})")

    # Project logical cursor into resized model image space
    mw, mh = cap.model_size
    lw, lh = cap.logical_size
    mx = (cursor_x / lw) * mw
    my = (cursor_y / lh) * mh

    # Round-trip back to logical screen points
    mapped_x, mapped_y = cap.model_px_to_screen(mx, my)
    print(f"Round-trip cursor (logical): ({mapped_x}, {mapped_y})")

    # Draw a red crosshair on the captured image at the projected cursor location
    debug_img = cap.image.copy()
    draw = ImageDraw.Draw(debug_img)
    r = 12
    draw.ellipse((mx - r, my - r, mx + r, my + r), outline="red", width=3)
    draw.line((mx - 20, my, mx + 20, my), fill="red", width=2)
    draw.line((mx, my - 20, mx, my + 20), fill="red", width=2)

    debug_img.save("debug_capture.png")
    print("Saved debug_capture.png — open it in VS Code to verify the crosshair position.")


if __name__ == "__main__":
    main()
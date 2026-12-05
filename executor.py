import subprocess
import time
from pathlib import Path
import pyautogui
from PIL import ImageDraw

from actions import AgentAction
from screen import CaptureResult

# Slamming the mouse cursor to any screen corner immediately raises pyautogui.FailSafeException
pyautogui.FAILSAFE = True


class ActionExecutor:
    def __init__(
        self,
        dry_run: bool = True,
        confirm: bool = True,
        post_action_delay: float = 0.5,
        debug_dir: str = "debug_steps",
    ):
        self.dry_run = dry_run
        self.confirm = confirm
        self.post_action_delay = post_action_delay
        self.debug_dir = Path(debug_dir)
        if self.dry_run:
            self.debug_dir.mkdir(exist_ok=True)

    def execute(self, action: AgentAction, capture: CaptureResult, step_num: int = 1) -> bool:
        """Execute a single validated action. Returns True if executed, False if skipped/aborted."""
        screen_coords = None
        if action.x is not None and action.y is not None:
            screen_coords = capture.model_px_to_screen(action.x, action.y)

        print(f"\n[Step {step_num}] Thought: {action.thought}")
        print(f"[Step {step_num}] Action:  {action.action}", end="")
        if screen_coords:
            print(f" at screen {screen_coords} (model px: {action.x}, {action.y})")
        elif action.text:
            print(f" text={action.text!r}")
        elif action.keys:
            print(f" keys={action.keys}")
        elif action.scroll_dy is not None:
            print(f" dy={action.scroll_dy}")
        else:
            print()

        if action.action == "done":
            print(f"[Done] {action.summary or 'Goal complete.'}")
            return True

        # Dry-run mode: save annotated screenshot instead of touching mouse/keyboard
        if self.dry_run:
            self._save_dry_run_preview(action, capture, step_num)
            return True

        # Optional human-in-the-loop confirmation before live execution
        if self.confirm:
            reply = input("Execute this action? [y/N]: ").strip().lower()
            if reply not in {"y", "yes"}:
                print("[Skipped] Action cancelled by user.")
                return False

        # Live execution via PyAutoGUI
        if action.action == "click" and screen_coords:
            pyautogui.click(screen_coords[0], screen_coords[1])
        elif action.action == "double_click" and screen_coords:
            pyautogui.doubleClick(screen_coords[0], screen_coords[1])
        elif action.action == "right_click" and screen_coords:
            pyautogui.rightClick(screen_coords[0], screen_coords[1])
        elif action.action == "type" and action.text:
            for ch in action.text:
                escaped = ch.replace("\\", "\\\\").replace('"', '\\"')
                subprocess.run(
                    ["osascript", "-e", f'tell application "System Events" to keystroke "{escaped}"'],
                    check=False,
                )
                time.sleep(0.05)
        elif action.action == "hotkey" and action.keys:
            modifiers = action.keys[:-1]
            final_key = action.keys[-1]
            for mod in modifiers:
                pyautogui.keyDown(mod)
                time.sleep(0.05)
            pyautogui.press(final_key)
            time.sleep(0.05)
            for mod in reversed(modifiers):
                pyautogui.keyUp(mod)
        elif action.action == "scroll" and action.scroll_dy is not None:
            pyautogui.scroll(action.scroll_dy)
        elif action.action == "wait":
            time.sleep(action.seconds or 1.0)
            return True
        elif action.action == "open_app" and action.app_name:
            subprocess.run(["open", "-a", action.app_name], check=False)
            time.sleep(0.5)
            subprocess.run(
                ["osascript", "-e", f'tell application "{action.app_name}" to activate'],
                check=False,
            )
            time.sleep(0.8)
            return True

        time.sleep(self.post_action_delay)
        return True

    def _save_dry_run_preview(
        self, action: AgentAction, capture: CaptureResult, step_num: int
    ) -> None:
        img = capture.image.copy()
        draw = ImageDraw.Draw(img)

        if action.bbox_2d:
            x1, y1, x2, y2 = action.bbox_2d
            draw.rectangle((x1, y1, x2, y2), outline="yellow", width=3)

        if action.x is not None and action.y is not None:
            r = 10
            draw.ellipse((action.x - r, action.y - r, action.x + r, action.y + r), outline="lime", width=3)
            draw.line((action.x - 18, action.y, action.x + 18, action.y), fill="lime", width=2)
            draw.line((action.x, action.y - 18, action.x, action.y + 18), fill="lime", width=2)

        out_path = self.debug_dir / f"step_{step_num:02d}_{action.action}.png"
        img.save(out_path)
        print(f"[Dry-Run] Saved preview to {out_path}")
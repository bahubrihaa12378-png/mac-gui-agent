import subprocess
import argparse
import hashlib
import time
from typing import List, Optional, Tuple
from PIL import Image
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from metrics import StepMetrics, RunMetrics, get_peak_metal_gb, reset_peak_metal
from screen import ScreenCapture
from prompts import build_prompt
from actions import AgentAction, parse_action
from executor import ActionExecutor

MODEL_ID = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"

def get_frontmost_app() -> str:
    """Return the name of the currently focused macOS application."""
    res = subprocess.run(
        [
            "osascript",
            "-e",
            'tell application "System Events" to get name of first application process whose frontmost is true',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() or "Unknown"

def image_fingerprint(img: Image.Image) -> str:
    """Fast, low-res grayscale hash to detect whether the screen visually changed."""
    tiny = img.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    return hashlib.md5(tiny.tobytes()).hexdigest()


def action_signature(action: AgentAction) -> Tuple:
    """Normalized tuple representing an action for duplicate detection."""
    return (
        action.action,
        action.app_name,
        action.x,
        action.y,
        action.text,
        tuple(action.keys) if action.keys else None,
        action.scroll_dy,
    )


def format_history_entry(step: int, action: AgentAction) -> str:
    """Compact one-line summary of an executed step for the next prompt."""
    detail = ""
    if action.app_name:
        detail = f" app={action.app_name!r} (already opened)"
    elif action.x is not None and action.y is not None:
        detail = f" at ({action.x}, {action.y})"
    elif action.text:
        detail = f" text={action.text!r}"
    elif action.keys:
        detail = f" keys={action.keys}"
    elif action.scroll_dy is not None:
        detail = f" dy={action.scroll_dy}"
    return f"Step {step}: {action.action}{detail} — {action.thought}"

class DesktopAgent:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        max_width: int = 960,
        dry_run: bool = False,
        confirm: bool = True,
        post_action_delay: float = 0.8,
    ):
        print(f"Loading {model_id}...")
        t0 = time.perf_counter()
        self.model, self.processor = load(model_id)
        self.config = self.model.config
        print(f"Model ready in {time.perf_counter() - t0:.2f}s")

        self.model_id = model_id
        self.max_width = max_width
        self.capturer = ScreenCapture(max_width=max_width)
        self.executor = ActionExecutor(
            dry_run=dry_run,
            confirm=confirm,
            post_action_delay=post_action_delay,
        )

    def run(self, goal: str, max_steps: int = 8, task_name: str = "ad_hoc") -> RunMetrics:
        history: List[str] = []
        prev_hash: Optional[str] = None
        prev_sig: Optional[Tuple] = None
        feedback = ""

        reset_peak_metal()
        run_t0 = time.perf_counter()
        metrics = RunMetrics(
            task_name=task_name,
            goal=goal,
            model_id=self.model_id,
            max_width=self.max_width,
        )

        print(f"\n=== Goal: {goal} (max_steps={max_steps}) ===")
        print("Starting in 2 seconds... (Slam cursor to any corner to abort)")
        time.sleep(2)

        for step in range(1, max_steps + 1):
            step_t0 = time.perf_counter()
            sm = StepMetrics(step=step)
            print(f"\n--- Step {step}/{max_steps} ---")

            # 1. OBSERVE
            t0 = time.perf_counter()
            cap = self.capturer.capture()
            curr_hash = image_fingerprint(cap.image)
            active_app = get_frontmost_app()
            sm.capture_ms = (time.perf_counter() - t0) * 1000

            if prev_hash is not None and curr_hash == prev_hash and not feedback:
                feedback = "The screen did not change after the last action. Try a different step."
                print(f"[Warning] {feedback}")

            # 2. THINK
            temp = 0.4 if feedback else 0.0
            prompt_text = build_prompt(
                goal=goal,
                model_size=cap.model_size,
                history=history,
                feedback=feedback,
                active_app=active_app,
            )
            feedback = ""
            formatted_prompt = apply_chat_template(
                self.processor, self.config, prompt_text, num_images=1
            )

            t0 = time.perf_counter()
            result = generate(
                self.model,
                self.processor,
                formatted_prompt,
                [cap.image],
                max_tokens=96,
                temperature=temp,
                verbose=False,
            )
            sm.inference_ms = (time.perf_counter() - t0) * 1000
            raw_text = result.text if hasattr(result, "text") else str(result)
            print(f"Inference: {sm.inference_ms / 1000:.2f}s")

            # 3. PARSE
            t0 = time.perf_counter()
            try:
                action = parse_action(raw_text)
                sm.action = action.action
            except Exception as e:
                sm.parse_ms = (time.perf_counter() - t0) * 1000
                sm.parse_error = True
                sm.total_ms = (time.perf_counter() - step_t0) * 1000
                metrics.parse_errors += 1
                metrics.steps.append(sm)
                feedback = f"Invalid JSON ({e}). Output ONLY a single valid JSON object."
                print(f"[Parse Error] {feedback}")
                prev_hash = curr_hash
                continue
            sm.parse_ms = (time.perf_counter() - t0) * 1000

            # Duplicate check
            curr_sig = action_signature(action)
            if prev_sig is not None and curr_sig == prev_sig and action.action != "wait":
                sm.blocked = True
                sm.total_ms = (time.perf_counter() - step_t0) * 1000
                metrics.blocked_retries += 1
                metrics.steps.append(sm)
                if action.action == "open_app":
                    feedback = (
                        f"'{action.app_name}' is ALREADY open and focused. "
                        "Do NOT call 'open_app' again—proceed to the next part of the goal, "
                        "or output 'done' if opening the app was the entire goal."
                    )
                elif action.action == "type":
                    feedback = (
                        "That text was ALREADY typed. Press Return using hotkey ['return'], "
                        "or output 'done' if the final result is already on screen."
                    )
                elif action.action == "hotkey":
                    feedback = (
                        f"Hotkey {action.keys} was ALREADY pressed. "
                        "If the goal is now complete on screen, output 'done' immediately."
                    )
                else:
                    feedback = f"Action '{action.action}' was ALREADY executed. Choose a different next step."
                print(f"[Blocked] {feedback}")
                prev_hash = curr_hash
                continue

            # 4. ACT
            t0 = time.perf_counter()
            executed = self.executor.execute(action, cap, step_num=step)
            sm.exec_ms = (time.perf_counter() - t0) * 1000
            sm.total_ms = (time.perf_counter() - step_t0) * 1000
            metrics.steps.append(sm)

            if action.action == "done":
                metrics.finished = True
                break

            if executed:
                history.append(format_history_entry(step, action))
            else:
                feedback = f"User skipped {action.action}. Try another action."

            prev_hash = curr_hash
            prev_sig = curr_sig

        metrics.steps_taken = len(metrics.steps)
        metrics.total_time_s = time.perf_counter() - run_t0
        metrics.peak_metal_gb = get_peak_metal_gb()
        metrics.print_summary()
        return metrics

def main():
    parser = argparse.ArgumentParser(description="Local multi-step macOS GUI agent.")
    parser.add_argument("goal", type=str, help="Multi-step desktop task to perform.")
    parser.add_argument("--max-steps", type=int, default=8, help="Maximum loop iterations.")
    parser.add_argument("--dry-run", action="store_true", help="Save previews without clicking or typing.")
    parser.add_argument("--no-confirm", action="store_true", help="Run autonomously without y/N prompts.")
    args = parser.parse_args()

    agent = DesktopAgent(
        dry_run=args.dry_run,
        confirm=not args.no_confirm,
    )
    agent.run(goal=args.goal, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
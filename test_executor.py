import argparse
import time
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template

from screen import ScreenCapture
from prompts import build_prompt
from actions import parse_action
from executor import ActionExecutor

MODEL_ID = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"


def main():
    parser = argparse.ArgumentParser(description="Test single-step VLM grounding + execution.")
    parser.add_argument("goal", type=str, help="Single UI instruction to test.")
    parser.add_argument("--execute", action="store_true", help="Actually move mouse / type (disables dry-run).")
    parser.add_argument("--no-confirm", action="store_true", help="Skip the y/N prompt before executing.")
    args = parser.parse_args()

    print(f"Loading {MODEL_ID}...")
    model, processor = load(MODEL_ID)
    config = model.config

    capturer = ScreenCapture(max_width=960)
    executor = ActionExecutor(dry_run=not args.execute, confirm=not args.no_confirm)

    print("Capturing screen in 2 seconds...")
    time.sleep(2)
    cap = capturer.capture()

    prompt_text = build_prompt(goal=args.goal, model_size=cap.model_size)
    formatted_prompt = apply_chat_template(processor, config, prompt_text, num_images=1)

    t0 = time.perf_counter()
    result = generate(
        model,
        processor,
        formatted_prompt,
        [cap.image],
        max_tokens=160,
        temperature=0.0,
        verbose=False,
    )
    raw_text = result.text if hasattr(result, "text") else str(result)
    print(f"Inference finished in {time.perf_counter() - t0:.2f}s")

    action = parse_action(raw_text)
    executor.execute(action, cap, step_num=1)


if __name__ == "__main__":
    main()
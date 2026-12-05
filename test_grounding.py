import sys
import time
from PIL import ImageDraw
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template

from screen import ScreenCapture
from prompts import build_prompt
from actions import parse_action

MODEL_ID = MODEL_ID = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"


def main():
    goal = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "Click on the Apple menu icon in the top-left corner of the screen."
    )

    print(f"Loading {MODEL_ID}...")
    model, processor = load(MODEL_ID)
    config = model.config

    capturer = ScreenCapture(max_width=960)
    print(f"Goal: {goal}")
    print("Capturing screen in 2 seconds...")
    time.sleep(2)

    cap = capturer.capture()
    prompt_text = build_prompt(goal=goal, model_size=cap.model_size)
    formatted_prompt = apply_chat_template(
        processor,
        config,
        prompt_text,
        num_images=1,
    )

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
    elapsed = time.perf_counter() - t0

    # Handle both string and GenerationResult objects across mlx-vlm versions
    raw_text = result.text if hasattr(result, "text") else str(result)
    print(f"\n--- Raw Model Output ({elapsed:.2f}s) ---\n{raw_text}\n")

    action = parse_action(raw_text)
    print("--- Parsed & Validated Action ---")
    print(action.model_dump_json(indent=2, exclude_none=True))

    if action.x is not None and action.y is not None:
        sx, sy = cap.model_px_to_screen(action.x, action.y)
        print(f"\nbbox_2d: {action.bbox_2d}")
        print(f"Derived center px: ({action.x}, {action.y}) -> macOS logical pt: ({sx}, {sy})")

        debug_img = cap.image.copy()
        draw = ImageDraw.Draw(debug_img)

        if action.bbox_2d:
            x1, y1, x2, y2 = action.bbox_2d
            draw.rectangle((x1, y1, x2, y2), outline="yellow", width=3)

        r = 10
        draw.ellipse((action.x - r, action.y - r, action.x + r, action.y + r), outline="lime", width=3)
        draw.line((action.x - 18, action.y, action.x + 18, action.y), fill="lime", width=2)
        draw.line((action.x, action.y - 18, action.x, action.y + 18), fill="lime", width=2)
        debug_img.save("debug_grounding.png")
        print("Saved debug_grounding.png — inspect it in VS Code to verify bbox + center accuracy.")


if __name__ == "__main__":
    main()
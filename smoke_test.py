import time
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template

MODEL_ID = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
# Swap to "mlx-community/UI-TARS-1.5-7B-4bit" whenever you want to test UI-TARS

def main():
    print(f"Loading {MODEL_ID}...")
    t0 = time.perf_counter()
    model, processor = load(MODEL_ID)
    config = model.config
    print(f"Loaded in {time.perf_counter() - t0:.2f}s")

    image = ["test_screen.png"]
    prompt = "List 3 clickable UI elements visible in this screenshot."

    formatted_prompt = apply_chat_template(
        processor,
        config,
        prompt,
        num_images=len(image),
    )

    t1 = time.perf_counter()
    output = generate(
        model,
        processor,
        formatted_prompt,
        image,
        max_tokens=128,
        temperature=0.0,
        verbose=True,
    )
    print(f"\n--- Inference finished in {time.perf_counter() - t1:.2f}s ---")
    print(output)

if __name__ == "__main__":
    main()
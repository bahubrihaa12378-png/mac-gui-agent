# macOS Local GUI Agent (`mlx-vlm`)

A lightweight, autonomous macOS desktop agent that runs locally on Apple Silicon using **MLX** (`mlx-vlm`), **Qwen2.5-VL-3B-Instruct-4bit**, and native macOS automation (`pyautogui`, `osascript`, and `mss`).

Built to operate within 8 GB unified memory constraints while maintaining Retina-safe coordinate grounding, Pydantic action validation, and repeatable latency benchmarking.

## Architecture

The agent runs a modular **Observe → Think → Parse → Act** loop:

* **`screen.py`** — Fast Retina-safe screen capture via `mss`, resizing frames (`960px` or `768px` max width) and mapping model pixel coordinates (`bbox_2d` centers) back to macOS logical screen points.
* **`prompts.py`** — Structured system prompt enforcing single-object JSON output, active-app awareness, and action constraints.
* **`actions.py`** — Pydantic v2 schema (`AgentAction`) and `raw_decode`-based JSON extraction to safely handle extra trailing tokens.
* **`executor.py`** — Action execution layer with dry-run preview rendering, interactive `y/N` confirmation, `pyautogui.FAILSAFE` corner abort, `open -a` + AppleScript app activation, and `System Events` keystroke input for reliable symbol typing.
* **`agent.py`** — Multi-step `DesktopAgent` loop with warm model caching, grayscale screen-change fingerprinting, active-app context injection, and duplicate-action blocking.
* **`metrics.py` & `benchmark.py`** — Per-step stage timing (`capture`, `inference`, `parse`, `execute`), Metal peak memory tracking, and a repeatable multi-task benchmark runner.

## Requirements

* macOS on Apple Silicon (M1/M2/M3/M4)
* Python 3.10+
* macOS **Screen Recording** and **Accessibility** permissions granted to your terminal / VS Code

## Setup

```bash
# Create and activate a virtual environment (or Conda env)
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

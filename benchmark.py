import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional
from dataclasses import dataclass

from agent import DesktopAgent, get_frontmost_app, MODEL_ID


@dataclass
class BenchmarkTask:
    name: str
    goal: str
    max_steps: int
    setup: Optional[Callable[[], None]] = None
    verify: Optional[Callable[[], bool]] = None


def quit_app(app_name: str) -> None:
    subprocess.run(
        ["osascript", "-e", f'tell application "{app_name}" to quit'],
        capture_output=True,
        check=False,
    )
    time.sleep(0.5)


def frontmost_is(expected: str) -> bool:
    return expected.lower() in get_frontmost_app().lower()


TASKS: List[BenchmarkTask] = [
    BenchmarkTask(
        name="calc_multiply",
        goal="Open Calculator, type 42*18, and press return",
        max_steps=6,
        setup=lambda: quit_app("Calculator"),
        verify=lambda: frontmost_is("Calculator"),
    ),
    BenchmarkTask(
        name="calc_addition",
        goal="Open Calculator, type 125+375, and press return",
        max_steps=6,
        setup=lambda: quit_app("Calculator"),
        verify=lambda: frontmost_is("Calculator"),
    ),
    BenchmarkTask(
        name="open_notes",
        goal="Open Notes and stop once it is open",
        max_steps=4,
        setup=lambda: quit_app("Notes"),
        verify=lambda: frontmost_is("Notes"),
    ),
]


def main():
    parser = argparse.ArgumentParser(description="Run repeatable macOS GUI agent benchmarks.")
    parser.add_argument("--max-width", type=int, default=960, help="Capture resize width in pixels.")
    parser.add_argument("--out", type=str, default="benchmark_results.json", help="Output JSON log path.")
    args = parser.parse_args()

    agent = DesktopAgent(
        model_id=MODEL_ID,
        max_width=args.max_width,
        dry_run=False,
        confirm=False,
    )

    results = []
    for task in TASKS:
        print(f"\n================ BENCHMARK: {task.name} ================")
        if task.setup:
            task.setup()

        run_metrics = agent.run(goal=task.goal, max_steps=task.max_steps, task_name=task.name)
        if task.verify:
            run_metrics.verified = task.verify()
        results.append(run_metrics)

    # Print summary table
    print("\n================ BENCHMARK SUMMARY ================")
    header = f"{'Task':<16} {'Done':<6} {'Verif':<6} {'Steps':<6} {'AvgInf(s)':<10} {'Total(s)':<9} {'ParseErr':<9} {'Blocked':<8} {'PeakGB':<7}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.task_name:<16} "
            f"{str(r.finished):<6} "
            f"{str(r.verified):<6} "
            f"{r.steps_taken:<6} "
            f"{r.avg_stage_ms('inference_ms') / 1000:<10.2f} "
            f"{r.total_time_s:<9.2f} "
            f"{r.parse_errors:<9} "
            f"{r.blocked_retries:<8} "
            f"{r.peak_metal_gb:<7.2f}"
        )

    # Save JSON report
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_id": MODEL_ID,
        "max_width": args.max_width,
        "runs": [r.to_dict() for r in results],
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nSaved benchmark report to {args.out}")


if __name__ == "__main__":
    main()

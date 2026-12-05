from dataclasses import dataclass, field, asdict
from typing import List, Optional
import mlx.core as mx


def get_peak_metal_gb() -> float:
    """Return peak MLX Metal memory usage in GB (handles MLX API versions)."""
    try:
        if hasattr(mx, "get_peak_memory"):
            return mx.get_peak_memory() / (1024 ** 3)
        return mx.metal.get_peak_memory() / (1024 ** 3)
    except Exception:
        return 0.0


def reset_peak_metal() -> None:
    try:
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
            mx.metal.reset_peak_memory()
    except Exception:
        pass


@dataclass
class StepMetrics:
    step: int
    capture_ms: float = 0.0
    inference_ms: float = 0.0
    parse_ms: float = 0.0
    exec_ms: float = 0.0
    total_ms: float = 0.0
    action: str = "error"
    blocked: bool = False
    parse_error: bool = False


@dataclass
class RunMetrics:
    task_name: str
    goal: str
    model_id: str
    max_width: int
    finished: bool = False
    verified: Optional[bool] = None
    steps_taken: int = 0
    parse_errors: int = 0
    blocked_retries: int = 0
    total_time_s: float = 0.0
    peak_metal_gb: float = 0.0
    steps: List[StepMetrics] = field(default_factory=list)

    def avg_stage_ms(self, attr: str) -> float:
        if not self.steps:
            return 0.0
        return sum(getattr(s, attr) for s in self.steps) / len(self.steps)

    def to_dict(self) -> dict:
        return asdict(self)

    def print_summary(self) -> None:
        print("\n--- Latency Breakdown (Average per Step) ---")
        print(f"  Capture:   {self.avg_stage_ms('capture_ms'):7.1f} ms")
        print(f"  Inference: {self.avg_stage_ms('inference_ms'):7.1f} ms")
        print(f"  Parse:     {self.avg_stage_ms('parse_ms'):7.1f} ms")
        print(f"  Execute:   {self.avg_stage_ms('exec_ms'):7.1f} ms")
        print(f"  Total/step:{self.avg_stage_ms('total_ms'):7.1f} ms")
        print(
            f"  Run total: {self.total_time_s:.2f}s | Steps: {self.steps_taken} | "
            f"Peak Metal RAM: {self.peak_metal_gb:.2f} GB"
        )
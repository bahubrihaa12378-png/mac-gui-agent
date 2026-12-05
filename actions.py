import json
import re
from typing import List, Literal, Optional
from pydantic import BaseModel, Field, model_validator

ActionType = Literal[
    "open_app",
    "click",
    "double_click",
    "right_click",
    "type",
    "hotkey",
    "scroll",
    "wait",
    "done",
]


class AgentAction(BaseModel):
    thought: str = Field(..., description="Brief reasoning for the next step.")
    action: ActionType
    bbox_2d: Optional[List[int]] = Field(
        None, description="Target bounding box [x1, y1, x2, y2] in image pixels."
    )
    x: Optional[int] = Field(None, description="Derived click X pixel coordinate.")
    y: Optional[int] = Field(None, description="Derived click Y pixel coordinate.")
    text: Optional[str] = Field(None, description="Text to type.")
    keys: Optional[List[str]] = Field(None, description="Hotkey sequence, e.g. ['command', 'space'].")
    scroll_dy: Optional[int] = Field(None, description="Vertical scroll amount (positive=up, negative=down).")
    seconds: Optional[float] = Field(None, description="Wait duration in seconds.")
    summary: Optional[str] = Field(None, description="Final summary when action is 'done'.")
    app_name: Optional[str] = Field(None, description="macOS application name to open, e.g. 'Calculator'.")

    @model_validator(mode="after")
    def validate_and_derive_coords(self) -> "AgentAction":
        if self.action in {"click", "double_click", "right_click"}:
            if self.bbox_2d is not None:
                if len(self.bbox_2d) == 4:
                    x1, y1, x2, y2 = self.bbox_2d
                    self.x = (x1 + x2) // 2
                    self.y = (y1 + y2) // 2
                elif len(self.bbox_2d) == 2:
                    self.x, self.y = self.bbox_2d
                    self.bbox_2d = None
                else:
                    raise ValueError(f"'bbox_2d' must have 4 (or 2) integers, got {self.bbox_2d}")
        elif self.action == "type" and not self.text:
            raise ValueError("Action 'type' requires non-empty 'text'.")
        elif self.action == "hotkey" and not self.keys:
            raise ValueError("Action 'hotkey' requires a non-empty 'keys' list.")
        elif self.action == "scroll" and self.scroll_dy is None:
            raise ValueError("Action 'scroll' requires 'scroll_dy'.")
        elif self.action == "wait" and self.seconds is None:
            self.seconds = 1.0
        elif self.action == "open_app" and not self.app_name:
            raise ValueError("Action 'open_app' requires 'app_name'.")
        return self


def parse_action(raw_output: str) -> AgentAction:
    """Extract and validate the first valid JSON object from model output."""
    cleaned = raw_output.strip()

    # Prefer the first fenced JSON block if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    text_to_parse = fence_match.group(1) if fence_match else cleaned

    start = text_to_parse.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in model output:\n{raw_output}")

    decoder = json.JSONDecoder()
    data, _ = decoder.raw_decode(text_to_parse, start)
    return AgentAction.model_validate(data)
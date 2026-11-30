"""Configuration for one Tianji parallel-jaw gripper."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from ..config import RobotConfig


@RobotConfig.register_subclass("tianji_gripper")
@dataclass(kw_only=True)
class TianjiGripperConfig(RobotConfig):
    side: Literal["left", "right"] = "left"
    ros_namespace: str = "/tj"
    read_only: bool = False
    connect_timeout_s: float = 5.0
    state_timeout_s: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.side not in ("left", "right"):
            raise ValueError("Expected left or right gripper")
        namespace = self.ros_namespace.strip("/")
        self.ros_namespace = f"/{namespace}" if namespace else ""
        if not all(
            isfinite(timeout) and timeout > 0 for timeout in (self.connect_timeout_s, self.state_timeout_s)
        ):
            raise ValueError("Gripper timeouts must be finite and positive")

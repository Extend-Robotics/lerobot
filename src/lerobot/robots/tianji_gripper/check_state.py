"""Read Tianji gripper feedback without moving the grippers.

The SDK transport needs exclusive access to the Marvin SDK connection. Run it
with Pico teleop and Apex Robot disconnected. The ROS transport uses Apex Tool.
"""

import argparse
import json
from contextlib import ExitStack
from math import isfinite
from time import monotonic, sleep
from typing import Literal, cast

from . import TianjiGripper, TianjiGripperConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("ros2", "sdk"), default="ros2")
    parser.add_argument("--side", choices=("left", "right", "both"), default="both")
    parser.add_argument("--ros-namespace", default="/tj")
    parser.add_argument("--robot-ip", default="6.6.7.190", help="Motion controller IPv4 address for SDK")
    parser.add_argument("--model", choices=("dm4310",), help="Confirmed motor model for SDK queries")
    parser.add_argument("--left-id", type=int, default=1, help="Left DM motor ID for SDK")
    parser.add_argument("--right-id", type=int, default=2, help="Right DM motor ID for SDK")
    parser.add_argument("--timeout", type=float, default=5.0, help="Seconds to wait for each gripper")
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds to sample (0 for one reading)")
    args = parser.parse_args()
    if not isfinite(args.duration) or args.duration < 0:
        parser.error("--duration must be finite and nonnegative")
    if not isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")

    sides: tuple[Literal["left", "right"], ...]
    sides = ("left", "right") if args.side == "both" else (cast(Literal["left", "right"], args.side),)
    try:
        with ExitStack() as stack:
            if args.transport == "sdk":
                from .sdk_state import Dm4310FeedbackTimeoutError, open_dm4310_reader

                if args.model is None:
                    parser.error("--transport sdk requires --model dm4310 for confirmed DM4310 hardware")
                motor_ids = {side: args.left_id if side == "left" else args.right_id for side in sides}
                if not all(1 <= motor_id <= 15 for motor_id in motor_ids.values()):
                    parser.error("DM4310 motor IDs must be between 1 and 15")
                reader = stack.enter_context(open_dm4310_reader(args.robot_ip, motor_ids))
            else:
                grippers = {
                    side: stack.enter_context(
                        TianjiGripper(
                            TianjiGripperConfig(
                                side=side,
                                ros_namespace=args.ros_namespace,
                                read_only=True,
                                connect_timeout_s=args.timeout,
                            )
                        )
                    )
                    for side in sides
                }
            deadline = monotonic() + args.duration
            while True:
                if args.transport == "sdk":
                    try:
                        state = reader.read(args.timeout)
                    except Dm4310FeedbackTimeoutError as exc:
                        if exc.states:
                            print(json.dumps(exc.states), flush=True)
                        raise
                else:
                    state = {side: gripper.get_observation() for side, gripper in grippers.items()}
                print(json.dumps(state), flush=True)
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                sleep(min(0.2, remaining))
    except (ImportError, OSError, ValueError) as exc:
        parser.exit(1, f"Tianji gripper state check failed: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import monotonic, sleep
from typing import Literal

from lerobot.cameras.zmq.tianji_receiver import TianjiCameraReceiver, TianjiCameraSetConfig
from lerobot.lerobot_types import RobotAction, RobotObservation

from ..config import RobotConfig
from ..robot import Robot
from ..tianji_gripper.sdk_control import Dm4310Control, Dm4310GripperConfig
from ._sdk.fx_robot import Marvin_Robot
from ._sdk.structure_data import DCSS

logger = logging.getLogger(__name__)

# Marvin feedback is ordered arm A (left), then arm B (right).
JOINT_NAMES = tuple(f"{side}_joint_{i}.pos" for side in ("left", "right") for i in range(1, 8))
WUJI_START_JOINTS = (85, -90, -90, -95, -10, 40, 0, -85, -90, 90, -95, 10, 40, 0)
IDLE = 0
POSITION_FOLLOW = 1
IMPEDANCE = 3
FAULT = 100
TianjiIkBackend = Literal["native", "urdf_qp", "urdf_sqp"]
WUJI_JOINT_STIFFNESS = (4.0, 4.0, 4.0, 3.2, 2.0, 2.0, 2.0)
WUJI_JOINT_DAMPING = (1.0, 1.0, 1.0, 0.8, 0.8, 0.8, 0.8)


@RobotConfig.register_subclass("tianji")
@dataclass(kw_only=True)
class TianjiConfig(RobotConfig):
    robot_ip: str
    control_mode: Literal["position", "joint_impedance"] = "position"
    clear_faults_on_connect: bool = False
    enable_position_control_on_connect: bool = False
    move_to_start_on_connect: bool = False
    max_target_delta_deg: float = 180.0
    kinematics_library: Path | None = None
    kinematics_model: Path | None = None
    kinematics_urdf: Path | None = None
    pico_wrist_calibration: Path | None = None
    ik_backend: TianjiIkBackend = "native"
    ik_posture_weight: float = 0.0
    ik_wrist_posture_weight: float = 1.0
    ik_max_seed_delta_deg: float = 15.0
    enable_grippers_on_connect: bool = False
    # Clip small policy overshoots to calibrated endpoints. Zero keeps strict validation.
    gripper_clip_tolerance_rad: float = 0.0
    left_gripper: Dm4310GripperConfig | None = None
    right_gripper: Dm4310GripperConfig | None = None
    camera_set: TianjiCameraSetConfig | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.control_mode not in ("position", "joint_impedance"):
            raise ValueError(f"Unsupported Tianji control mode: {self.control_mode}")
        if not isfinite(self.max_target_delta_deg) or self.max_target_delta_deg <= 0:
            raise ValueError("max_target_delta_deg must be positive and finite")
        if not isfinite(self.gripper_clip_tolerance_rad) or self.gripper_clip_tolerance_rad < 0:
            raise ValueError("gripper_clip_tolerance_rad must be nonnegative and finite")
        if self.ik_backend not in ("native", "urdf_qp", "urdf_sqp"):
            raise ValueError(f"Unsupported Tianji IK backend: {self.ik_backend}")
        if self.ik_backend != "native" and self.kinematics_urdf is None:
            raise ValueError(f"Tianji {self.ik_backend} IK requires robot.kinematics_urdf")
        if not isfinite(self.ik_posture_weight) or self.ik_posture_weight < 0:
            raise ValueError("ik_posture_weight must be finite and nonnegative")
        if not isfinite(self.ik_wrist_posture_weight) or self.ik_wrist_posture_weight < 0:
            raise ValueError("ik_wrist_posture_weight must be finite and nonnegative")
        if not isfinite(self.ik_max_seed_delta_deg) or self.ik_max_seed_delta_deg <= 0:
            raise ValueError("ik_max_seed_delta_deg must be positive and finite")


class Tianji(Robot):
    """Dual-arm Ethernet driver. Joint positions and targets are in degrees.

    The Marvin SDK binary lives in _sdk/lib/ next to the vendored wrapper.
    """

    config_class = TianjiConfig
    name = "tianji"

    def __init__(self, config: TianjiConfig):
        self._gripper_endpoints = {
            f"{side}_gripper.pos": gripper.endpoints(side)
            for side, gripper in (("left", config.left_gripper), ("right", config.right_gripper))
            if gripper is not None
        }
        super().__init__(config)
        self.config = config
        self.camera_set = TianjiCameraReceiver(config.camera_set) if config.camera_set else None
        self._sdk: Marvin_Robot | None = None
        self._gripper_control: Dm4310Control | None = None
        self._position_control_requested = False
        self._last_action_frames: tuple[int, int] | None = None
        self._last_sent_action: RobotAction | None = None
        self._active_state = IMPEDANCE if config.control_mode == "joint_impedance" else POSITION_FOLLOW

    @property
    def last_sent_action(self) -> RobotAction | None:
        return None if self._last_sent_action is None else self._last_sent_action.copy()

    @property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        return {
            **self.action_features,
            **(self.camera_set.config.image_features if self.camera_set else {}),
        }

    @property
    def action_features(self) -> dict[str, type]:
        return {
            **dict.fromkeys(JOINT_NAMES, float),
            **dict.fromkeys(self.gripper_endpoints, float),
        }

    @property
    def gripper_endpoints(self) -> dict[str, tuple[float, float]]:
        return self._gripper_endpoints.copy()

    @property
    def is_connected(self) -> bool:
        return self._sdk is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def connect(self, calibrate: bool = True, *, read_only: bool = False) -> None:
        if self.is_connected:
            raise ConnectionError("Tianji is already connected")
        try:
            if self.camera_set is not None:
                self.camera_set.connect()
            sdk = Marvin_Robot()
            if sdk.connect(self.config.robot_ip) != 1:
                raise ConnectionError(f"Marvin SDK could not connect to {self.config.robot_ip}")
            self._sdk = sdk
            deadline = monotonic() + 2
            while not all(output["frame_serial"] for output in sdk.subscribe(DCSS())["outputs"]):
                if monotonic() >= deadline:
                    raise TimeoutError("Tianji did not return joint feedback")
                sdk.request_feedback()
                sleep(0.02)
            motor_ids: dict[Literal["left", "right"], int] = {}
            if self.config.left_gripper is not None:
                motor_ids["left"] = self.config.left_gripper.motor_id
            if self.config.right_gripper is not None:
                motor_ids["right"] = self.config.right_gripper.motor_id
            if motor_ids:
                self._gripper_control = Dm4310Control(sdk, motor_ids)
                self._gripper_control.seed_feedback(
                    require_enabled=not read_only and not self.config.enable_grippers_on_connect
                )
                if self.config.enable_grippers_on_connect and not read_only:
                    self._gripper_control.enable_disabled()
            if self.config.clear_faults_on_connect and not read_only:
                self.clear_faults()
            if self.config.move_to_start_on_connect and not read_only:
                self._move_to_start(self.enable_position_control())
            elif self.config.enable_position_control_on_connect and not read_only:
                self.enable_position_control()
        except BaseException:
            self.disconnect()
            raise

    def _move_to_start(self, initial: RobotObservation) -> None:
        """Follow Wuji's quintic joint trajectory and verify both arms arrive."""
        goal = dict(zip(JOINT_NAMES, WUJI_START_JOINTS, strict=True))
        send_joints = self.send_action if self._gripper_control is None else self._send_joint_action
        began = monotonic()
        while True:
            feedback = self._read_feedback()
            self._check_arm_state(feedback, self._active_state)
            measured = self._joint_positions(feedback)
            elapsed = monotonic() - began
            error = max(abs(goal[key] - measured[key]) for key in JOINT_NAMES)
            if elapsed > 30:
                raise TimeoutError(f"Tianji startup pose timed out with {error:.2f} degrees remaining")
            t = min(elapsed / 3.0, 1.0)
            blend = t**3 * (10 - 15 * t + 6 * t**2)
            delta = {
                key: initial[key] + blend * (goal[key] - initial[key]) - measured[key] for key in JOINT_NAMES
            }
            # Allow feedback to lag the nominal trajectory while preserving the driver limit.
            scale = max(1.0, max(map(abs, delta.values())) / (0.8 * self.config.max_target_delta_deg))
            send_joints({key: measured[key] + delta[key] / scale for key in JOINT_NAMES})
            if t == 1 and scale == 1 and error <= 10.0:
                return
            sleep(0.03)

    def configure(self) -> None:
        pass

    def get_observation(self) -> RobotObservation:
        observation = self.get_state_observation()
        if self.camera_set is not None:
            observation.update(self.camera_set.latest().images)
        return observation

    def get_state_observation(self) -> RobotObservation:
        observation = self._joint_positions(self._read_feedback())
        if self._gripper_control is not None:
            observation.update(self._gripper_control.positions())
        return observation

    def _read_feedback(self) -> dict:
        if self._sdk is None:
            raise ConnectionError("Tianji is disconnected")
        return self._sdk.subscribe(DCSS())

    @staticmethod
    def _joint_positions(feedback: dict) -> dict[str, float]:
        left, right = feedback["outputs"]
        if not (left["frame_serial"] and right["frame_serial"]):
            raise OSError("Tianji joint feedback unavailable")
        positions = left["fb_joint_pos"] + right["fb_joint_pos"]
        if not all(isfinite(value) for value in positions):
            raise OSError("Tianji returned non-finite joint feedback")
        return dict(zip(JOINT_NAMES, positions, strict=True))

    def clear_faults(self) -> None:
        """Clear latched faults and wait for idle after the stop condition is resolved."""
        if self._sdk is None:
            raise ConnectionError("Tianji is disconnected")
        if self._position_control_requested:
            raise OSError("Clear Tianji faults before enabling position control")

        feedback = self._read_feedback()
        self._joint_positions(feedback)
        states = feedback["states"]
        if any(state["cur_state"] not in (IDLE, FAULT) for state in states):
            raise OSError("Both Tianji arms must be idle or faulted to clear faults")

        faulted_arms = tuple(
            arm
            for arm, state in zip(("A", "B"), states, strict=True)
            if state["err_code"] or state["cur_state"] == FAULT
        )
        if faulted_arms:
            self._sdk.clear_faults(faulted_arms)
            self._wait_for_arm_state(IDLE, wait_for_fault_clear=True)

    def enable_position_control(self) -> RobotObservation:
        """Seed both joint position targets and enter the configured control mode from idle."""
        if self._sdk is None:
            raise ConnectionError("Tianji is disconnected")
        self._last_action_frames = None
        feedback = self._read_feedback()
        self._check_arm_state(feedback, IDLE)
        previous_frames = tuple(output["frame_serial"] for output in feedback["outputs"])
        deadline = monotonic() + 2
        while True:
            feedback = self._read_feedback()
            self._check_arm_state(feedback, IDLE)
            left, right = feedback["outputs"]
            frames = (left["frame_serial"], right["frame_serial"])
            if all(frames) and all(
                current != previous for current, previous in zip(frames, previous_frames, strict=True)
            ):
                break
            if monotonic() >= deadline:
                raise TimeoutError(
                    "Both Tianji feedback streams must advance before position control "
                    f"(left frame {previous_frames[0]} -> {frames[0]}, "
                    f"right frame {previous_frames[1]} -> {frames[1]})"
                )
            self._sdk.request_feedback()
            sleep(0.01)
        current = self._joint_positions(feedback)
        joints = list(current.values())
        self._sdk.send_joint_positions(joints[:7], joints[7:], speed_ratio=10)
        self._last_sent_action = current.copy()
        sleep(0.02)

        self._position_control_requested = True
        self._sdk.set_arm_state(self._active_state)
        self._wait_for_arm_state(self._active_state)
        if self._active_state == IMPEDANCE:
            # The state readback confirms mode entry. Gain and type writes apply separately.
            self._sdk.set_joint_impedance_gains(WUJI_JOINT_STIFFNESS, WUJI_JOINT_DAMPING)
            sleep(0.5)
            self._check_arm_state(self._read_feedback(), IMPEDANCE)
            self._sdk.select_joint_impedance()
            sleep(0.5)
            self._check_arm_state(self._read_feedback(), IMPEDANCE)
            current = self.get_state_observation()
        return current

    def send_action(self, action: RobotAction) -> RobotAction:
        if self._sdk is None:
            raise ConnectionError("Tianji is disconnected")
        if action.keys() != self.action_features.keys():
            raise ValueError("Tianji requires targets for all 14 joints and all configured grippers")
        gripper_targets = {name: float(action[name]) for name in self._gripper_endpoints}
        for name, (opened, closed) in self._gripper_endpoints.items():
            lower, upper = sorted((opened, closed))
            target = gripper_targets[name]
            tolerance = self.config.gripper_clip_tolerance_rad
            if not lower - tolerance <= target <= upper + tolerance:
                raise ValueError(f"Tianji target for {name} lies outside its calibrated endpoints")
            gripper_targets[name] = max(lower, min(target, upper))
        grippers = self._gripper_control
        if grippers is not None:
            grippers.positions()
            grippers.require_enabled()
        targets = self._send_joint_action({name: float(action[name]) for name in JOINT_NAMES})
        if grippers is not None:
            grippers.send_positions(gripper_targets)
            targets.update(gripper_targets)
            self._last_sent_action = targets.copy()
        return targets

    def _send_joint_action(self, targets: dict[str, float]) -> RobotAction:
        if self._sdk is None:
            raise ConnectionError("Tianji is disconnected")
        if not self._position_control_requested:
            raise RuntimeError("Call enable_position_control() before sending Tianji actions")
        if not all(isfinite(value) for value in targets.values()):
            raise ValueError("Tianji joint targets must be finite")

        feedback = self._read_feedback()
        self._check_arm_state(feedback, self._active_state)
        left, right = feedback["outputs"]
        frames = (left["frame_serial"], right["frame_serial"])
        if self._last_action_frames is not None:
            for side, previous, current_frame in zip(
                ("left", "right"), self._last_action_frames, frames, strict=True
            ):
                if current_frame == previous:
                    logger.warning("Tianji %s feedback did not advance since the previous command", side)
        current = self._joint_positions(feedback)
        limit = self.config.max_target_delta_deg
        for name, target in targets.items():
            measured = current[name]
            clipped = max(measured - limit, min(target, measured + limit))
            if clipped != target:
                logger.warning(
                    "Tianji clipped %s target from %g to %g deg (measured %g deg, limit +/- %g deg)",
                    name,
                    target,
                    clipped,
                    measured,
                    limit,
                )
                targets[name] = clipped

        joints = list(targets.values())
        self._sdk.send_joint_positions(joints[:7], joints[7:])
        self._last_sent_action = targets.copy()
        self._last_action_frames = frames
        return targets

    @staticmethod
    def _check_arm_state(feedback: dict, expected: int) -> None:
        for arm, state in zip(("left", "right"), feedback["states"], strict=True):
            if state["err_code"] or state["cur_state"] != expected:
                raise OSError(
                    f"Tianji {arm} arm state {state['cur_state']} (expected {expected}), "
                    f"fault code {state['err_code']}"
                )

    def _wait_for_arm_state(
        self, expected: int, *, wait_for_fault_clear: bool = False, timeout_s: float = 2
    ) -> None:
        deadline = monotonic() + timeout_s
        while True:
            feedback = self._read_feedback()
            try:
                self._check_arm_state(feedback, expected)
            except OSError:
                faulted = any(state["err_code"] for state in feedback["states"])
                if monotonic() >= deadline or (faulted and not wait_for_fault_clear):
                    raise
                sleep(0.02)
            else:
                return

    def disconnect(self) -> None:
        try:
            self._disconnect_robot()
        finally:
            if self.camera_set is not None:
                self.camera_set.disconnect()

    def _disconnect_robot(self) -> None:
        if self._sdk is None:
            return
        try:
            if self._position_control_requested:
                sleep(0.02)  # Let the SDK transmit any queued position packet first.
                self._sdk.set_arm_state(IDLE)
                self._wait_for_arm_state(IDLE, timeout_s=5 if self._active_state == IMPEDANCE else 2)
        finally:
            try:
                try:
                    if self._gripper_control is not None:
                        self._gripper_control.restore_torque()
                finally:
                    if self._sdk.release_robot() != 1:
                        raise OSError("Marvin SDK could not release the Tianji connection")
            finally:
                self._sdk = None
                self._gripper_control = None
                self._position_control_requested = False
                self._last_action_frames = None
                self._last_sent_action = None

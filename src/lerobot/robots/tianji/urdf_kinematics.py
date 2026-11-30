"""Differential and nonlinear IK for the Gento Sky M6-CCS arm chains."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree

import numpy as np
from scipy.optimize import lsq_linear, minimize

from lerobot.utils.import_utils import _pinocchio_available, require_package

from .kinematics import _POSITION_SCALE, _STEP_SCALE, TianjiKinematics

if TYPE_CHECKING or _pinocchio_available:
    import pinocchio as pin

_JOINT_IDENTITY = np.eye(7)
_POSE_WEIGHTS = np.array([_POSITION_SCALE**2] * 3 + [1.0] * 3)
_WRIST_SIGNS = np.array([1, 1, -1, -1])


class _ArmChain:
    def __init__(self, root: ElementTree.Element, suffix: str):
        base, flange = f"Base_{suffix}", f"flange_{suffix}"
        # Isolate the fixed-base arm. The full URDF also describes head, waist and wheels.
        joints = {joint.find("child").attrib["link"]: joint for joint in root.findall("joint")}
        chain = []
        link = flange
        visited = set()
        while link != base:
            if link in visited or link not in joints:
                raise ValueError(f"Tianji URDF must contain a chain from {base} to {flange}")
            visited.add(link)
            joint = joints[link]
            chain.append(joint)
            link = joint.find("parent").attrib["link"]
        moving_joints = [joint.get("type") for joint in chain if joint.get("type") != "fixed"]
        if moving_joints != ["revolute"] * 7:
            raise ValueError(f"Tianji URDF chain to {flange} must have seven revolute joints")

        robot = ElementTree.Element("robot", name=f"tianji_arm_{suffix}")
        for joint in reversed(chain):
            ElementTree.SubElement(robot, "link", name=joint.find("parent").attrib["link"])
            robot.append(joint)
        ElementTree.SubElement(robot, "link", name=flange)
        ElementTree.SubElement(robot, "link", name="marvin_flange")
        # The URDF models an 88 mm flange. The native M6 model uses 95 mm.
        offset = ElementTree.SubElement(robot, "joint", name="marvin_flange_offset", type="fixed")
        ElementTree.SubElement(offset, "parent", link=flange)
        ElementTree.SubElement(offset, "child", link="marvin_flange")
        ElementTree.SubElement(offset, "origin", xyz="0 0 0.007")
        self.model = pin.buildModelFromXML(ElementTree.tostring(robot, encoding="unicode"))
        self.data = self.model.createData()
        self.flange = self.model.getFrameId("marvin_flange")

    def forward(self, joints_rad: np.ndarray) -> np.ndarray:
        pin.framesForwardKinematics(self.model, self.data, joints_rad)
        return self.data.oMf[self.flange].homogeneous

    def pose_error_and_jacobian(
        self, joints_rad: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        pose = self.forward(joints_rad)
        jacobian = pin.computeFrameJacobian(
            self.model, self.data, joints_rad, self.flange, pin.LOCAL_WORLD_ALIGNED
        )
        position_error = pose[:3, 3] - target[:3, 3]
        relative_rotation = pose[:3, :3] @ target[:3, :3].T
        rotation_error = pin.log3(relative_rotation)
        # Convert angular velocity into the derivative of the rotation-vector residual.
        jacobian[3:] = pin.Jlog3(relative_rotation.T) @ jacobian[3:]
        return np.r_[position_error, rotation_error], jacobian


class TianjiUrdfKinematics(TianjiKinematics):
    """Fit one damped, box-constrained joint step per tick using an analytic Jacobian."""

    def __init__(self, library_path: Path, model_path: Path, posture_weight: float, *, urdf_path: Path):
        require_package("pin", extra="kinematics", import_name="pinocchio")
        path = urdf_path.expanduser()
        try:
            root = ElementTree.parse(path).getroot()
        except (OSError, ElementTree.ParseError) as error:
            raise ValueError(f"Could not read Tianji URDF at {path}: {error}") from error
        self._arms = tuple(_ArmChain(root, suffix) for suffix in ("L", "R"))
        super().__init__(library_path, model_path, posture_weight)
        for side, arm in enumerate(self._arms):
            lower = np.maximum(self._joint_bounds[side, :, 0], np.rad2deg(arm.model.lowerPositionLimit))
            upper = np.minimum(self._joint_bounds[side, :, 1], np.rad2deg(arm.model.upperPositionLimit))
            if not np.isfinite([lower, upper]).all() or np.any(lower >= upper):
                raise ValueError(f"Tianji URDF joint limits conflict with the Marvin model for arm {side}")
            self._joint_bounds[side] = np.column_stack((lower, upper))
            # Verify frame, joint order and angle convention before opening a robot connection.
            home = self._home_deg[side]
            for joints in (np.zeros(7), home, *(home + 20 * _JOINT_IDENTITY)):
                expected = super().forward(side, joints)
                actual = self.forward(side, joints)
                distance = np.linalg.norm(expected[:3, 3] - actual[:3, 3])
                angle = np.linalg.norm(pin.log3(expected[:3, :3] @ actual[:3, :3].T))
                if not np.isfinite([distance, angle]).all() or distance > 0.0005 or angle > np.deg2rad(0.1):
                    raise ValueError(f"Tianji URDF flange FK does not match the Marvin model for arm {side}")

    def forward(self, side: int, joints: np.ndarray) -> np.ndarray:
        return self._arms[side].forward(np.deg2rad(joints))

    def solve_local(
        self,
        side: int,
        target: np.ndarray,
        reference: np.ndarray,
        max_step_deg: float,
        *,
        measured: np.ndarray | None = None,
    ) -> np.ndarray | None:
        if measured is None:
            measured = reference
        lower, upper = self._joint_step_bounds(side, reference, measured, max_step_deg)
        if np.any(lower >= upper):
            return None

        arm = self._arms[side]
        error, jacobian = arm.pose_error_and_jacobian(np.deg2rad(reference), target)
        jacobian[:3] *= _POSITION_SCALE
        task_matrix = np.vstack((jacobian, _STEP_SCALE * _JOINT_IDENTITY))
        residual = np.r_[_POSITION_SCALE * error[:3], error[3:], np.zeros(7)]
        if self._posture_scale:
            posture_scale = self._tracking_posture_scale(np.linalg.norm(error[:3]), np.linalg.norm(error[3:]))
            task_matrix = np.vstack((task_matrix, posture_scale * _JOINT_IDENTITY))
            residual = np.r_[residual, posture_scale * np.deg2rad(reference - self._home_deg[side])]

        result = lsq_linear(
            task_matrix, -residual, bounds=(np.deg2rad(lower), np.deg2rad(upper)), method="bvls"
        )
        if not result.success or not np.isfinite(result.x).all():
            return None
        return self._bounded_wrist_candidate(side, reference, np.rad2deg(result.x), lower, upper)


class TianjiSqpKinematics(TianjiUrdfKinematics):
    """Optimize the nonlinear flange pose under joint and coupled wrist limits."""

    def __init__(
        self,
        library_path: Path,
        model_path: Path,
        posture_weight: float,
        *,
        urdf_path: Path,
        wrist_posture_weight: float,
    ):
        super().__init__(library_path, model_path, posture_weight, urdf_path=urdf_path)
        self._posture_weights = np.array([posture_weight] * 5 + [wrist_posture_weight] * 2)
        self._home_rad = np.deg2rad(self._home_deg)
        self._velocity_limits = np.array([arm.model.velocityLimit for arm in self._arms])
        if not np.isfinite(self._velocity_limits).all() or np.any(self._velocity_limits <= 0):
            raise ValueError("Tianji SQP requires positive URDF velocity limits for all arm joints")

    def solve_local(
        self,
        side: int,
        target: np.ndarray,
        reference: np.ndarray,
        max_step_deg: float,
        *,
        measured: np.ndarray | None = None,
        dt_s: float = 0.02,
    ) -> np.ndarray | None:
        if measured is None:
            measured = reference
        lower_deg, upper_deg = self._joint_step_bounds(side, reference, measured, max_step_deg)
        max_step_rad = self._velocity_limits[side] * dt_s
        lower = np.maximum(np.deg2rad(lower_deg), -max_step_rad)
        upper = np.minimum(np.deg2rad(upper_deg), max_step_rad)
        if np.any(lower > upper):
            return None

        arm = self._arms[side]
        reference_rad = np.deg2rad(reference)
        home_error = reference_rad - self._home_rad[side]
        step_weight = _STEP_SCALE**2
        quadratic, linear, offset = self._wrist_limits[side].T

        def objective(step: np.ndarray) -> tuple[float, np.ndarray]:
            error, jacobian = arm.pose_error_and_jacobian(reference_rad + step, target)
            weighted_error = _POSE_WEIGHTS * error
            posture_error = home_error + step
            posture_gradient = self._posture_weights * posture_error
            cost = 0.5 * (
                error @ weighted_error + step_weight * np.dot(step, step) + posture_error @ posture_gradient
            )
            gradient = jacobian.T @ weighted_error + step_weight * step + posture_gradient
            return cost, gradient

        def wrist_margin(step: np.ndarray) -> np.ndarray:
            j6, j7 = reference[-2:] + np.rad2deg(step[-2:])
            return np.deg2rad(_WRIST_SIGNS * (quadratic * j6**2 + linear * j6 + offset - j7))

        def wrist_constraint(step: np.ndarray) -> np.ndarray:
            # Give SLSQP numerical room inside the exact envelope.
            return wrist_margin(step) - 1e-7

        def wrist_jacobian(step: np.ndarray) -> np.ndarray:
            j6 = reference[-2] + np.rad2deg(step[-2])
            jacobian = np.zeros((4, 7))
            jacobian[:, -2] = _WRIST_SIGNS * (2 * quadratic * j6 + linear)
            jacobian[:, -1] = -_WRIST_SIGNS
            return jacobian

        initial = np.clip(np.zeros(7), lower, upper)
        result = minimize(
            objective,
            initial,
            method="SLSQP",
            jac=True,
            bounds=list(zip(lower, upper, strict=True)),
            constraints={"type": "ineq", "fun": wrist_constraint, "jac": wrist_jacobian},
            options={"maxiter": 20, "ftol": 1e-9},
        )
        # A feasible iterate is usable at the iteration limit. Keep the warm
        # start when the optimizer has no feasible improvement.
        initial_feasible = np.all(wrist_margin(initial) >= 0)
        if np.isfinite(result.x).all():
            step = np.clip(result.x, lower, upper)
            if np.all(wrist_margin(step) >= 0):
                cost = objective(step)[0]
                if np.isfinite(cost) and (not initial_feasible or cost <= objective(initial)[0]):
                    return reference + np.rad2deg(step)
        if initial_feasible:
            return reference + np.rad2deg(initial)
        return None

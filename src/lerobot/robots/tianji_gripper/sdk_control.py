"""DM4310 position control on an existing Marvin SDK connection."""

from contextlib import ExitStack
from dataclasses import dataclass
from time import monotonic, sleep

from lerobot.motors.damiao.tables import CAN_CMD_DISABLE, CAN_CMD_ENABLE

from ..tianji._sdk.fx_robot import Marvin_Robot
from .sdk_state import CAN_FRAME, DM_STATUS_REQUEST, Dm4310StateReader, Side

POSITION_MIN_RAD = -12.5
POSITION_MAX_RAD = 12.5
FEEDBACK_TIMEOUT_S = 0.25
FEEDBACK_QUERY_AFTER_S = 0.04
FEEDBACK_WAIT_AFTER_S = FEEDBACK_TIMEOUT_S / 2
STATUS_RETRY_S = 0.008


@dataclass(kw_only=True)
class Dm4310GripperConfig:
    motor_id: int
    open_rad: float | None = None
    closed_rad: float | None = None

    def endpoints(self, side: str) -> tuple[float, float]:
        if not 1 <= self.motor_id <= 15:
            raise ValueError(f"Tianji {side} DM4310 motor ID must be between 1 and 15")
        if self.open_rad is None or self.closed_rad is None:
            raise ValueError(
                f"Set both measured {side}_gripper endpoints, open_rad and closed_rad, in radians"
            )
        if self.open_rad == self.closed_rad or not all(
            POSITION_MIN_RAD <= value <= POSITION_MAX_RAD for value in (self.open_rad, self.closed_rad)
        ):
            raise ValueError(
                f"Tianji {side} gripper endpoints must be distinct angles within [-12.5, 12.5] rad"
            )
        return self.open_rad, self.closed_rad


def _position_frame(motor_id: int, angle: float) -> bytes:
    # Gento's MIT position baseline: zero velocity and feed-forward torque,
    # Kp=3.0, Kd=0.12. Values use the DM4310 bit widths and truncation rule.
    position = int((angle - POSITION_MIN_RAD) / (POSITION_MAX_RAD - POSITION_MIN_RAD) * 65535)
    return CAN_FRAME.pack(motor_id, position.to_bytes(2, "big") + bytes.fromhex("7f f0 18 06 27 ff"))


class Dm4310Control(Dm4310StateReader):
    def __init__(self, sdk: Marvin_Robot, motor_ids: dict[Side, int]):
        super().__init__(sdk, motor_ids)
        self._torque_cleanup = ExitStack()
        self._streaming = False
        self._last_status_request: dict[Side, float] = {}
        self._states: dict[Side, dict[str, float | int]] = {}
        self._received_at: dict[Side, float] = {}

    def seed_feedback(self, *, require_enabled: bool) -> None:
        states = self.read(timeout=2.0)
        self._states = {side: states[side] for side in self._motor_ids}
        self._received_at = dict.fromkeys(self._motor_ids, monotonic())
        if require_enabled:
            self.require_enabled()

    def enable_disabled(self) -> None:
        # Check every configured motor before energizing either side.
        for side, state in self._states.items():
            if state["status_code"] not in (0, 1):
                raise OSError(f"Tianji {side} gripper reported fault status {state['status_code']}")
        for side, state in self._states.items():
            if state["status_code"] == 0:
                # An enable can reach the motor even if its acknowledgement is lost.
                self._torque_cleanup.callback(self._set_torque, side, False)
                self._set_torque(side, True)

    def restore_torque(self) -> None:
        self._torque_cleanup.close()

    def _set_torque(self, side: Side, enabled: bool) -> None:
        motor_id = self._motor_ids[side]
        mode = CAN_CMD_ENABLE if enabled else CAN_CMD_DISABLE
        packet = CAN_FRAME.pack(motor_id, b"\xff" * 7 + bytes([mode]))
        deadline = monotonic() + 2.0
        next_send = 0.0
        while monotonic() < deadline:
            if monotonic() >= next_send:
                # The SDK has one outgoing slot per terminal. A previous frame
                # can still occupy it during startup or error cleanup.
                try:
                    self._send_frame(side, packet)
                except OSError:
                    sleep(0.005)
                    continue
                next_send = monotonic() + 0.1
                packet = DM_STATUS_REQUEST.pack(0x7FF, motor_id, 0xCC)
            state = self._receive_state(side)
            if state is not None:
                self._states[side] = state
                self._received_at[side] = monotonic()
                status = state["status_code"]
                if status == int(enabled):
                    return
                if status not in (0, 1):
                    raise OSError(f"Tianji {side} gripper reported fault status {status}")
            sleep(0.005)
        raise TimeoutError(f"Tianji {side} gripper did not confirm torque status {int(enabled)}")

    def _poll_streaming_feedback(self) -> None:
        while True:
            wait_for_reply = False
            for side, motor_id in self._motor_ids.items():
                for _ in range(8):
                    state = self._receive_state(side)
                    if state is None:
                        break
                    self._states[side] = state
                    self._received_at[side] = monotonic()
                now = monotonic()
                age = now - self._received_at[side]
                # if age > FEEDBACK_TIMEOUT_S:
                #     raise TimeoutError(
                #         f"Tianji {side} gripper feedback expired ({age * 1000:.0f} ms since last reply)"
                #     )
                if age < FEEDBACK_QUERY_AFTER_S:
                    continue
                if now - self._last_status_request.get(side, float("-inf")) >= STATUS_RETRY_S:
                    request = DM_STATUS_REQUEST.pack(0x7FF, motor_id, 0xCC)
                    if self._try_send_frame(side, request):
                        self._last_status_request[side] = now
                if age >= FEEDBACK_WAIT_AFTER_S:
                    wait_for_reply = True
            if not wait_for_reply:
                return
            # Hold new targets during a prolonged gap and query between control ticks.
            # Only a valid motor reply resets the 250 ms feedback deadline.
            sleep(0.002)

    def positions(self) -> dict[str, float]:
        if self._streaming:
            self._poll_streaming_feedback()
        elif any(monotonic() - received > FEEDBACK_TIMEOUT_S for received in self._received_at.values()):
            self.seed_feedback(require_enabled=False)
        return {f"{side}_gripper.pos": float(state["gripper.pos"]) for side, state in self._states.items()}

    def require_enabled(self) -> None:
        for side, state in self._states.items():
            if state["status_code"] != 1:
                raise OSError(
                    f"Tianji {side} gripper is not enabled and fault-free (status {state['status_code']})"
                )

    def send_positions(self, targets: dict[str, float]) -> None:
        self._streaming = True
        for side, motor_id in self._motor_ids.items():
            self._send_frame(side, _position_frame(motor_id, targets[f"{side}_gripper.pos"]))

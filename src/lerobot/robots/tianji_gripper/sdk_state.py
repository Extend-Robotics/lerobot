"""Read DM4310 state via Marvin SDK Terminal A/B CAN passthrough."""

import ctypes
from collections.abc import Iterator
from contextlib import contextmanager
from struct import Struct
from time import monotonic, sleep
from typing import Literal

from ..tianji._sdk.fx_robot import Marvin_Robot

Side = Literal["left", "right"]
TERMINALS = {"left": "A", "right": "B"}
CAN_CHANNEL = 1
TERMINAL_BUFFER_SIZE = 256
# Marvin's terminal packet is a little-endian CAN ID followed by eight payload bytes.
CAN_FRAME = Struct("<I8s")
DM_STATUS_REQUEST = Struct("<IHB5x")


class Dm4310FeedbackTimeoutError(TimeoutError):
    def __init__(self, missing: dict[Side, int], states: dict[Side, dict[str, float | int]]):
        self.states = states
        grippers = ", ".join(f"{side} (ID {motor_id})" for side, motor_id in missing.items())
        super().__init__(f"No DM4310 reply from {grippers}. Check gripper model, power, wiring and IDs.")


def _decode_status(packet: bytes, motor_id: int) -> dict[str, float | int] | None:
    if len(packet) == CAN_FRAME.size:
        can_id, data = CAN_FRAME.unpack(packet)
    elif len(packet) == 8:
        can_id, data = 0, packet
    else:
        return None
    if can_id not in (0, motor_id, motor_id + 0x10) or (data[0] & 0x0F) != motor_id:
        return None
    position = int.from_bytes(data[1:3], "big")
    velocity = (data[3] << 4) | (data[4] >> 4)
    torque = ((data[4] & 0x0F) << 8) | data[5]
    return {
        "gripper.pos": position * (25.0 / 65535) - 12.5,
        "gripper.vel": velocity * (60.0 / 4095) - 30.0,
        "gripper.effort": torque * (20.0 / 4095) - 10.0,
        "status_code": data[0] >> 4,
        "mos_temperature_c": data[6],
        "motor_temperature_c": data[7],
    }


class Dm4310StateReader:
    """Request motor feedback only. Position is motor angle in radians."""

    def __init__(self, sdk: Marvin_Robot, motor_ids: dict[Side, int]):
        self._motor_ids = motor_ids
        self._send = {}
        self._receive = {}
        self._buffer = (ctypes.c_ubyte * TERMINAL_BUFFER_SIZE)()
        byte_ptr = ctypes.POINTER(ctypes.c_ubyte)
        for side in motor_ids:
            terminal = TERMINALS[side]
            send = getattr(sdk.robot, f"OnSetChData{terminal}")
            send.argtypes = [byte_ptr, ctypes.c_long, ctypes.c_long]
            send.restype = ctypes.c_bool
            receive = getattr(sdk.robot, f"OnGetChData{terminal}")
            receive.argtypes = [byte_ptr, ctypes.POINTER(ctypes.c_long)]
            receive.restype = ctypes.c_long
            self._send[side] = send
            self._receive[side] = receive

    def _try_send_frame(self, side: Side, packet: bytes) -> bool:
        self._buffer[: len(packet)] = packet
        return self._send[side](self._buffer, len(packet), CAN_CHANNEL)

    def _send_frame(self, side: Side, packet: bytes) -> None:
        # Each terminal has one transmit slot, drained by the SDK's 1 ms worker.
        # A status request and a position target can occur in the same control tick.
        deadline = monotonic() + 0.003
        while not self._try_send_frame(side, packet):
            if monotonic() >= deadline:
                raise OSError(f"Marvin SDK could not send a CAN frame to the {side} gripper")
            sleep(0.0005)

    def _receive_state(self, side: Side) -> dict[str, float | int] | None:
        # The installed SDK validates the input channel before returning the frame's channel.
        channel = ctypes.c_long(CAN_CHANNEL)
        length = self._receive[side](self._buffer, ctypes.byref(channel))
        if channel.value != CAN_CHANNEL or length not in (8, CAN_FRAME.size):
            return None
        return _decode_status(bytes(self._buffer[:length]), self._motor_ids[side])

    def read(self, timeout: float) -> dict[str, dict[str, float | int]]:
        pending = self._motor_ids.copy()
        states: dict[Side, dict[str, float | int]] = {}
        deadline = monotonic() + timeout
        next_request = 0.0
        while pending and monotonic() < deadline:
            now = monotonic()
            if now >= next_request:
                for side, motor_id in pending.items():
                    # DM refresh_motor_status request. This does not change the motor mode or target.
                    self._send_frame(side, DM_STATUS_REQUEST.pack(0x7FF, motor_id, 0xCC))
                next_request = now + 0.1
            for side in list(pending):
                state = self._receive_state(side)
                if state is not None:
                    states[side] = state
                    del pending[side]
            if pending:
                sleep(0.005)
        if pending:
            raise Dm4310FeedbackTimeoutError(pending, states)
        return {side: states[side] for side in self._motor_ids}


@contextmanager
def open_dm4310_reader(robot_ip: str, motor_ids: dict[Side, int]) -> Iterator[Dm4310StateReader]:
    sdk = Marvin_Robot()
    reader = Dm4310StateReader(sdk, motor_ids)
    if sdk.connect(robot_ip) != 1:
        raise ConnectionError(f"Marvin SDK could not connect to {robot_ip}")
    try:
        local_log_off = sdk.robot.OnLocalLogOff
        local_log_off.argtypes = []
        local_log_off.restype = None
        local_log_off()
        yield reader
    finally:
        sdk.release_robot()

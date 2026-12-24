from unittest.mock import Mock

import pytest

from lerobot.processor.factory import make_default_teleop_action_processor
from lerobot.robots.tianji import Tianji, TianjiConfig
from lerobot.robots.tianji.tianji import JOINT_NAMES
from lerobot.robots.tianji_gripper import sdk_control
from lerobot.robots.tianji_gripper.sdk_control import Dm4310Control, Dm4310GripperConfig
from lerobot.robots.tianji_gripper.sdk_state import CAN_FRAME
from lerobot.teleoperators.bi_pico4.tianji_processor import POSE_FIELDS, PicoToTianjiJoints

LEFT = "left_gripper.pos"
RIGHT = "right_gripper.pos"


def test_trigger_targets_follow_each_side_without_clutch():
    arm_observation = dict.fromkeys(JOINT_NAMES, 0.0)
    step = PicoToTianjiJoints(
        solver=Mock(),
        clock=lambda: 1.0,
        gripper_endpoints={LEFT: (-0.25, 0.75), RIGHT: (0.75, -0.5)},
    )
    pipeline = make_default_teleop_action_processor()
    pipeline.steps = [step]
    raw = {"sample_time": 1.0, "left.grip": 0.0, "right.grip": 0.0}
    for side in ("head", "left", "right"):
        pose = (0, 0, 0, 0, 0, 0, 1)
        raw.update({f"{side}.{field}": value for field, value in zip(POSE_FIELDS, pose, strict=True)})

    for trigger, left, right in ((0.0, -0.25, 0.75), (0.5, 0.25, 0.125), (1.0, 0.75, -0.5)):
        raw.update({"left.trigger": trigger, "right.trigger": trigger})
        assert pipeline((raw, arm_observation)) == arm_observation | {LEFT: left, RIGHT: right}
    raw["right.trigger"] = float("nan")
    with pytest.raises(ValueError, match="right trigger"):
        pipeline((raw, arm_observation))
    step.solver.forward.assert_not_called()


def test_gripper_clip_tolerance_keeps_commands_inside_calibration():
    robot = Tianji(
        TianjiConfig(
            robot_ip="127.0.0.1",
            gripper_clip_tolerance_rad=0.05,
            left_gripper=Dm4310GripperConfig(motor_id=1, open_rad=0.0, closed_rad=1.4),
            right_gripper=Dm4310GripperConfig(motor_id=2, open_rad=1.4, closed_rad=0.0),
        )
    )
    robot._sdk = Mock()
    robot._gripper_control = Mock()
    joints = dict.fromkeys(JOINT_NAMES, 0.0)
    robot._send_joint_action = Mock(return_value=joints.copy())
    for invalid in (-0.06, 1.46, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="outside"):
            robot.send_action(joints | {LEFT: invalid, RIGHT: 0.0})
    robot._send_joint_action.assert_not_called()
    robot._gripper_control.send_positions.assert_not_called()

    sent = robot.send_action(joints | {LEFT: -0.004, RIGHT: 1.41})
    assert sent == joints | {LEFT: 0.0, RIGHT: 1.4}
    robot._gripper_control.send_positions.assert_called_once_with({LEFT: 0.0, RIGHT: 1.4})
    robot._sdk = None


def test_arm_and_gripper_dispatch_validates_before_actuation(monkeypatch, tmp_path):
    robot = Tianji(
        TianjiConfig(
            robot_ip="127.0.0.1",
            calibration_dir=tmp_path,
            left_gripper=Dm4310GripperConfig(motor_id=1, open_rad=-0.25, closed_rad=0.75),
            right_gripper=Dm4310GripperConfig(motor_id=2, open_rad=0.75, closed_rad=0.0),
        )
    )
    sdk = Mock()
    robot._sdk = sdk
    robot._position_control_requested = True
    grippers = Dm4310Control(sdk, {"left": 1, "right": 2})
    robot._gripper_control = grippers
    feedback = {side: {"gripper.pos": 0.0, "status_code": 1} for side in ("left", "right")}
    monkeypatch.setattr(grippers, "read", lambda timeout: feedback)
    packets = []
    monkeypatch.setattr(grippers, "_send_frame", lambda side, packet: packets.append((side, packet)))
    monkeypatch.setattr(grippers, "_receive_state", lambda side: None)
    clock = Mock(return_value=1.0)
    monkeypatch.setattr(sdk_control, "monotonic", clock)
    grippers.seed_feedback(require_enabled=True)
    sdk.subscribe.return_value = {
        "outputs": [{"frame_serial": 1, "fb_joint_pos": [0.0] * 7}] * 2,
        "states": [{"cur_state": robot._active_state, "err_code": 0}] * 2,
    }
    joints = dict.fromkeys(JOINT_NAMES, 0.0)
    action = joints | {LEFT: 0.5, RIGHT: 0.0}
    assert robot.get_observation() == joints | {LEFT: 0.0, RIGHT: 0.0}
    with pytest.raises(ValueError, match="outside"):
        robot.send_action(action | {RIGHT: -0.01})
    sdk.send_joint_positions.assert_not_called()
    assert not packets
    assert robot.send_action(action) == action
    assert robot.last_sent_action == action
    assert packets == [
        ("left", CAN_FRAME.pack(1, bytes.fromhex("85 1e 7f f0 18 06 27 ff"))),
        ("right", CAN_FRAME.pack(2, bytes.fromhex("7f ff 7f f0 18 06 27 ff"))),
    ]
    clock.return_value = 1.3
    with pytest.raises(TimeoutError, match="gripper feedback expired"):
        robot.send_action(action)
    sdk.send_joint_positions.assert_called_once()
    assert len(packets) == 2
    robot._sdk = None


@pytest.mark.parametrize(
    "initial,read_only,auto,expected",
    [
        ((0, 0), False, True, None),
        ((1, 0), False, True, None),
        ((0, 0), True, True, None),
        ((0, 0), False, False, "not enabled"),
        ((0, 8), False, True, "fault status 8"),
    ],
)
def test_gripper_torque_lifecycle(monkeypatch, tmp_path, initial, read_only, auto, expected):
    from lerobot.robots.tianji import tianji as driver

    sdk = Mock()
    sdk.connect.return_value = sdk.release_robot.return_value = 1
    sdk.subscribe.return_value = {"outputs": [{"frame_serial": 1}] * 2}
    monkeypatch.setattr(driver, "Marvin_Robot", lambda: sdk)
    statuses = dict(zip(("left", "right"), initial, strict=True))
    events = []

    def state(side):
        return {"gripper.pos": 0.1, "status_code": statuses[side]}

    def send(control, side, packet):
        motor_id, payload = CAN_FRAME.unpack(packet)
        assert motor_id == {"left": 1, "right": 2}[side]
        assert payload[:7] == b"\xff" * 7
        statuses[side] = {0xFC: 1, 0xFD: 0}[payload[-1]]
        events.append((side, statuses[side]))

    monkeypatch.setattr(Dm4310Control, "read", lambda self, timeout: {s: state(s) for s in statuses})
    monkeypatch.setattr(Dm4310Control, "_receive_state", lambda self, side: state(side))
    monkeypatch.setattr(Dm4310Control, "_send_frame", send)
    robot = Tianji(
        TianjiConfig(
            robot_ip="127.0.0.1",
            calibration_dir=tmp_path,
            enable_grippers_on_connect=auto,
            left_gripper=Dm4310GripperConfig(motor_id=1, open_rad=0.0, closed_rad=1.2),
            right_gripper=Dm4310GripperConfig(motor_id=2, open_rad=0.0, closed_rad=1.2),
        )
    )
    if expected:
        with pytest.raises(OSError, match=expected):
            robot.connect(read_only=read_only)
        assert not events
    else:
        robot.connect(read_only=read_only)
        enabled_here = [
            side for side, status in zip(statuses, initial, strict=True) if status == 0 and not read_only
        ]
        assert events == [(side, 1) for side in enabled_here]
        robot.disconnect()
        assert events == [(side, 1) for side in enabled_here] + [(side, 0) for side in reversed(enabled_here)]
    sdk.release_robot.assert_called_once()


def test_unacknowledged_enable_is_rolled_back(monkeypatch):
    control = Dm4310Control(Mock(), {"left": 1, "right": 2})
    statuses = {"left": 0, "right": 0}

    def state(side):
        return {"gripper.pos": 0.0, "status_code": statuses[side]}

    monkeypatch.setattr(control, "read", lambda timeout: {s: state(s) for s in statuses})
    clock = [0.0]
    monkeypatch.setattr(sdk_control, "monotonic", lambda: clock[0])
    monkeypatch.setattr(sdk_control, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt))
    monkeypatch.setattr(control, "_receive_state", state)
    commands = []

    def send(side, packet):
        can_id, payload = CAN_FRAME.unpack(packet)
        if can_id != 0x7FF:
            commands.append((side, payload[-1]))
            if side == "left":
                statuses[side] = int(payload[-1] == 0xFC)

    monkeypatch.setattr(control, "_send_frame", send)
    control.seed_feedback(require_enabled=False)
    with pytest.raises(TimeoutError, match="right gripper did not confirm"):
        control.enable_disabled()
    control.restore_torque()
    assert commands == [("left", 0xFC), ("right", 0xFC), ("right", 0xFD), ("left", 0xFD)]


@pytest.mark.parametrize("quiet", ["left", "right"])
def test_streaming_refreshes_quiet_terminal_without_extending_deadline(monkeypatch, quiet):
    from lerobot.robots.tianji_gripper.sdk_state import DM_STATUS_REQUEST

    ids = {"left": 1, "right": 2}
    control = Dm4310Control(Mock(), ids)
    clock = [1.0]
    sample = {"gripper.pos": 0.0, "status_code": 1}
    incoming = {s: [] for s in ids}
    attempts = []

    def try_query(side, packet):
        assert side == quiet
        assert packet == DM_STATUS_REQUEST.pack(0x7FF, ids[quiet], 0xCC)
        attempts.append(clock[0])
        return len(attempts) > 1  # The terminal is busy on the first attempt.

    monkeypatch.setattr(sdk_control, "monotonic", lambda: clock[0])
    monkeypatch.setattr(control, "read", lambda timeout: dict.fromkeys(ids, sample))
    monkeypatch.setattr(control, "_receive_state", lambda s: incoming[s].pop() if incoming[s] else None)
    monkeypatch.setattr(control, "_send_frame", Mock())
    monkeypatch.setattr(control, "_try_send_frame", try_query)
    control.seed_feedback(require_enabled=True)
    control.send_positions({LEFT: 0.0, RIGHT: 0.0})

    other = "right" if quiet == "left" else "left"
    for t in (1.02, 1.05, 1.06, 1.061, 1.12):
        clock[0] = t
        incoming[other].append(sample)
        control.positions()
    assert attempts == [1.05, 1.06, 1.12]
    clock[0] = 1.14
    incoming[quiet].append({"gripper.pos": 0.4, "status_code": 1})
    assert control.positions()[f"{quiet}_gripper.pos"] == 0.4
    for t in (1.20, 1.26):
        clock[0] = t
        incoming[other].append(sample)
        control.positions()
    clock[0] = 1.28

    def advance(dt):
        clock[0] += dt
        incoming[other].append(sample)

    monkeypatch.setattr(sdk_control, "sleep", advance)
    with pytest.raises(TimeoutError, match=f"{quiet} gripper feedback expired"):
        control.positions()
    assert 1.39 <= clock[0] < 1.395


@pytest.mark.parametrize("permanently_busy", [False, True])
def test_position_frame_waits_for_terminal_slot(monkeypatch, permanently_busy):
    from lerobot.robots.tianji_gripper import sdk_state

    control = Dm4310Control(Mock(), {"left": 1})
    clock = [0.0]
    monkeypatch.setattr(sdk_state, "monotonic", lambda: clock[0])
    monkeypatch.setattr(sdk_state, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt))
    transmit = control._send["left"]
    transmit.side_effect = lambda *_: not permanently_busy and clock[0] >= 0.001
    if permanently_busy:
        with pytest.raises(OSError, match="left gripper"):
            control.send_positions({LEFT: 0.0})
        assert clock[0] < 0.005
    else:
        control.send_positions({LEFT: 0.0})
        assert transmit.call_count > 1

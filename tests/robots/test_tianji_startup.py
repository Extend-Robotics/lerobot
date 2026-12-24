from unittest.mock import Mock

import pytest

from lerobot.robots.tianji import Tianji, TianjiConfig, tianji as driver


@pytest.mark.parametrize("read_only, persistent", [(False, False), (True, False), (False, True)])
def test_connect_recovers_before_motion(monkeypatch, read_only, persistent):
    robot = Tianji(
        TianjiConfig(robot_ip="127.0.0.1", clear_faults_on_connect=True, move_to_start_on_connect=True)
    )
    sdk = Mock()
    monkeypatch.setattr(driver, "Marvin_Robot", lambda: sdk)
    sdk.connect.return_value = sdk.release_robot.return_value = 1
    feedback = {
        "outputs": [{"frame_serial": 1, "fb_joint_pos": [0.0] * 7}] * 2,
        "states": [{"err_code": 5, "cur_state": driver.FAULT}, {"err_code": 0, "cur_state": driver.IDLE}],
    }
    sdk.subscribe.return_value = feedback
    if not persistent:
        sdk.clear_faults.side_effect = lambda arms: feedback["states"][0].update(
            err_code=0, cur_state=driver.IDLE
        )
    clock = iter(range(100))
    monkeypatch.setattr(driver, "monotonic", lambda: next(clock))
    monkeypatch.setattr(driver, "sleep", lambda _: None)
    robot.enable_position_control = Mock()
    robot._move_to_start = Mock()
    if persistent:
        with pytest.raises(OSError, match="fault code"):
            robot.connect()
        assert not robot.is_connected
    else:
        robot.connect(read_only=read_only)
        robot.disconnect()
    if read_only:
        sdk.clear_faults.assert_not_called()
    else:
        sdk.clear_faults.assert_called_once_with(("A",))
    assert robot._move_to_start.called == (not persistent and not read_only)
    assert robot.enable_position_control.called == robot._move_to_start.called


@pytest.mark.parametrize("read_only", [False, True])
def test_connect_can_enable_control_in_place(monkeypatch, read_only):
    robot = Tianji(TianjiConfig(robot_ip="127.0.0.1", enable_position_control_on_connect=True))
    sdk = Mock()
    monkeypatch.setattr(driver, "Marvin_Robot", lambda: sdk)
    sdk.connect.return_value = sdk.release_robot.return_value = 1
    sdk.subscribe.return_value = {"outputs": [{"frame_serial": 1}] * 2}
    robot.enable_position_control = Mock()
    robot._move_to_start = Mock()

    robot.connect(read_only=read_only)
    robot.disconnect()

    assert robot.enable_position_control.call_count == (0 if read_only else 1)
    robot._move_to_start.assert_not_called()


def test_start_trajectory_follows_feedback(monkeypatch):
    robot = Tianji(TianjiConfig(robot_ip="127.0.0.1", max_target_delta_deg=2))
    positions = dict.fromkeys(driver.JOINT_NAMES, 0.0)
    clock = [0.0]
    monkeypatch.setattr(driver, "monotonic", lambda: clock[0])
    monkeypatch.setattr(driver, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt))
    robot._read_feedback = lambda: {
        "outputs": [{"frame_serial": 1, "fb_joint_pos": list(positions.values())[i : i + 7]} for i in (0, 7)],
        "states": [{"cur_state": driver.POSITION_FOLLOW, "err_code": 0}] * 2,
    }

    def follow(action):
        for key, target in action.items():
            assert abs(target - positions[key]) <= 2
            positions[key] += 0.6 * (target - positions[key])

    robot.send_action = follow
    robot._move_to_start(positions.copy())
    assert list(positions.values()) == pytest.approx(driver.WUJI_START_JOINTS, abs=1)


@pytest.mark.parametrize("stalled_arm", [None, 0, 1])
def test_activation_requests_fresh_feedback_from_both_arms(monkeypatch, stalled_arm):
    robot = Tianji(TianjiConfig(robot_ip="127.0.0.1"))
    sdk = Mock()
    sdk.connect.return_value = sdk.release_robot.return_value = 1
    frames = [10, 20]
    cabinet_state = driver.IDLE
    clock = [0.0]

    def feedback(_):
        return {
            "outputs": [{"frame_serial": frame, "fb_joint_pos": [float(frame)] * 7} for frame in frames],
            "states": [{"cur_state": cabinet_state, "err_code": 0}] * 2,
        }

    def request_feedback():
        for arm in range(2):
            if arm != stalled_arm:
                frames[arm] += 1

    def set_state(next_state):
        nonlocal cabinet_state
        cabinet_state = next_state

    sdk.subscribe.side_effect = feedback
    sdk.request_feedback.side_effect = request_feedback
    sdk.set_arm_state.side_effect = set_state
    monkeypatch.setattr(driver, "Marvin_Robot", lambda: sdk)
    monkeypatch.setattr(driver, "monotonic", lambda: clock[0])
    monkeypatch.setattr(driver, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt))

    robot.connect()
    try:
        if stalled_arm is None:
            robot.enable_position_control()
            sdk.request_feedback.assert_called_once_with()
            sdk.send_joint_positions.assert_called_once_with([11.0] * 7, [21.0] * 7, speed_ratio=10)
        else:
            stalled_frame = ("left frame 10 -> 10", "right frame 20 -> 20")[stalled_arm]
            with pytest.raises(TimeoutError, match=stalled_frame):
                robot.enable_position_control()
            sdk.request_feedback.assert_called()
            sdk.send_joint_positions.assert_not_called()
            sdk.set_arm_state.assert_not_called()
    finally:
        robot.disconnect()


@pytest.mark.parametrize("stalled_arm", ["left", "right"])
def test_repeated_feedback_warns_and_sends_action(stalled_arm: str, caplog: pytest.LogCaptureFixture) -> None:
    robot = Tianji(TianjiConfig(robot_ip="127.0.0.1"))
    sdk = Mock()
    robot._sdk = sdk
    robot._position_control_requested = True
    outputs = [{"frame_serial": 1, "fb_joint_pos": [0.0] * 7} for _ in range(2)]
    sdk.subscribe.return_value = {
        "outputs": outputs,
        "states": [{"cur_state": driver.POSITION_FOLLOW, "err_code": 0}] * 2,
    }
    robot.send_action(dict.fromkeys(driver.JOINT_NAMES, 0.0))
    outputs[1 if stalled_arm == "left" else 0]["frame_serial"] += 1
    robot.send_action(dict.fromkeys(driver.JOINT_NAMES, 1.0))

    assert caplog.messages == [f"Tianji {stalled_arm} feedback did not advance since the previous command"]
    sdk.send_joint_positions.assert_called_with([1.0] * 7, [1.0] * 7)


def test_joint_targets_clip_relative_to_feedback(caplog: pytest.LogCaptureFixture) -> None:
    robot = Tianji(TianjiConfig(robot_ip="127.0.0.1", max_target_delta_deg=2))
    sdk = Mock()
    robot._sdk = sdk
    robot._position_control_requested = True
    sdk.subscribe.return_value = {
        "outputs": [{"frame_serial": 1, "fb_joint_pos": [pos] * 7} for pos in (10.0, -5.0)],
        "states": [{"cur_state": driver.POSITION_FOLLOW, "err_code": 0}] * 2,
    }
    action = dict(zip(driver.JOINT_NAMES, [20.0, 8.0] + [11.0] * 5 + [-20.0, -3.0] + [-4.0] * 5, strict=True))
    expected = action | {"left_joint_1.pos": 12.0, "right_joint_1.pos": -7.0}

    assert robot.send_action(action) == expected
    assert robot.last_sent_action == expected
    sdk.send_joint_positions.assert_called_once_with([12.0, 8.0] + [11.0] * 5, [-7.0, -3.0] + [-4.0] * 5)
    assert len(caplog.messages) == 2
    assert "left_joint_1.pos" in caplog.messages[0]
    assert "right_joint_1.pos" in caplog.messages[1]


@pytest.mark.parametrize("control_mode, state", [("position", 1), ("joint_impedance", 3)])
def test_activation_configures_control_mode_before_startup(monkeypatch, control_mode, state):
    from unittest.mock import call

    robot = Tianji(
        TianjiConfig(robot_ip="127.0.0.1", control_mode=control_mode, move_to_start_on_connect=True)
    )
    sdk = Mock()
    sdk.connect.return_value = sdk.release_robot.return_value = 1
    cabinet_state = driver.IDLE
    serial = 0

    def feedback(_):
        nonlocal serial
        serial += 1
        return {
            "outputs": [{"frame_serial": serial, "fb_joint_pos": [0.0] * 7}] * 2,
            "states": [{"cur_state": cabinet_state, "err_code": 0}] * 2,
        }

    def set_state(next_state):
        nonlocal cabinet_state
        cabinet_state = next_state

    sdk.subscribe.side_effect = feedback
    sdk.set_arm_state.side_effect = set_state
    monkeypatch.setattr(driver, "Marvin_Robot", lambda: sdk)
    monkeypatch.setattr(driver, "sleep", lambda _: None)
    robot._move_to_start = lambda initial: robot.send_action(initial)
    robot.connect()
    assert robot.last_sent_action == dict.fromkeys(driver.JOINT_NAMES, 0.0)
    robot.disconnect()
    assert robot.last_sent_action is None
    command_calls = [entry for entry in sdk.method_calls if entry[0] != "subscribe"]
    expected = [
        call.connect("127.0.0.1"),
        call.send_joint_positions([0.0] * 7, [0.0] * 7, speed_ratio=10),
        call.set_arm_state(state),
    ]
    if control_mode == "joint_impedance":
        expected.extend(
            [
                call.set_joint_impedance_gains((2, 2, 2, 1.6, 1, 1, 1), (0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.2)),
                call.select_joint_impedance(),
            ]
        )
    expected += [
        call.send_joint_positions([0.0] * 7, [0.0] * 7),
        call.set_arm_state(driver.IDLE),
        call.release_robot(),
    ]
    assert command_calls == expected

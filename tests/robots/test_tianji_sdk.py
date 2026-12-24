# SPDX-License-Identifier: Apache-2.0
"""Exercise the command buffer without loading the native SDK or connecting to a robot."""

from unittest.mock import Mock, call

import pytest

from lerobot.robots.tianji._sdk import fx_robot


@pytest.fixture
def sdk() -> fx_robot.Marvin_Robot:
    wrapper = fx_robot.Marvin_Robot.__new__(fx_robot.Marvin_Robot)
    wrapper.robot = Mock()
    return wrapper


@pytest.mark.parametrize("status", [0, 1])
def test_connect_disables_local_logging_on_success(sdk, status: int) -> None:
    sdk.robot.OnLinkTo.return_value = status

    assert sdk.connect("192.0.2.1") == status

    expected_calls = [call.OnLinkTo(192, 0, 2, 1)]
    if status == 1:
        expected_calls.append(call.OnLocalLogOff())
    assert sdk.robot.mock_calls == expected_calls


@pytest.mark.parametrize("permanently_busy", [False, True])
def test_back_to_back_joint_commands(monkeypatch, sdk, permanently_busy: bool) -> None:
    now = 0.0

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr(fx_robot, "monotonic", lambda: now)
    monkeypatch.setattr(fx_robot, "sleep", advance)
    native = sdk.robot
    native.OnClearSet.side_effect = lambda: (
        not native.OnSetSend.called or (not permanently_busy and now >= 0.001)
    )
    sdk.send_joint_positions([0.0] * 7, [0.0] * 7)
    assert now == 0

    if permanently_busy:
        with pytest.raises(TimeoutError, match="clear the command buffer"):
            sdk.send_joint_positions([1.0] * 7, [2.0] * 7)
        assert now == pytest.approx(0.003)
        native.OnSetJointCmdPos_A.assert_called_once()
        native.OnSetJointCmdPos_B.assert_called_once()
        native.OnSetSend.assert_called_once()
    else:
        sdk.send_joint_positions([1.0] * 7, [2.0] * 7)
        assert now == pytest.approx(0.001)
        assert native.OnSetJointCmdPos_A.call_count == native.OnSetJointCmdPos_B.call_count == 2
        assert list(native.OnSetJointCmdPos_A.call_args.args[0]) == [1.0] * 7
        assert list(native.OnSetJointCmdPos_B.call_args.args[0]) == [2.0] * 7
        assert native.OnSetSend.call_count == 2


def test_failed_send_is_never_replayed(sdk) -> None:
    sdk.robot.OnSetSend.return_value = False
    with pytest.raises(OSError, match="queue joint positions"):
        sdk.send_joint_positions([1.0] * 7, [2.0] * 7)
    sdk.robot.OnClearSet.assert_called_once()
    sdk.robot.OnSetSend.assert_called_once()


def test_feedback_request_remains_nonblocking(sdk) -> None:
    sdk.robot.OnClearSet.return_value = False
    assert not sdk.request_feedback()
    sdk.robot.OnClearSet.assert_called_once()
    sdk.robot.OnSetSend.assert_not_called()

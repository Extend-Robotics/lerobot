# SPDX-License-Identifier: Apache-2.0
"""The Tianji recorder writes a row only on ticks with a fresh camera set."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from lerobot.cameras.zmq.protocol import CAMERA_ROLES, CameraFrame, FrameSet
from lerobot.cameras.zmq.tianji_receiver import CAMERA_SET_FEATURES, CameraSet, TianjiCameraSetConfig
from lerobot.processor import make_default_processors
from lerobot.robots.tianji import Tianji, TianjiConfig
from lerobot.robots.tianji_gripper.sdk_control import Dm4310GripperConfig
from lerobot.scripts import lerobot_record
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.feature_utils import hw_to_dataset_features


def test_tianji_records_each_camera_set_once_while_pico_sends_every_tick(tmp_path, monkeypatch):
    config = TianjiConfig(
        robot_ip="127.0.0.1",
        calibration_dir=tmp_path,
        left_gripper=Dm4310GripperConfig(motor_id=1, open_rad=0, closed_rad=1),
        right_gripper=Dm4310GripperConfig(motor_id=2, open_rad=0, closed_rad=1),
        camera_set=TianjiCameraSetConfig(width=4, height=2),
    )
    robot = Tianji(config)
    state = dict.fromkeys(robot.action_features, 0.0)
    assert len(state) == 16
    monkeypatch.setattr(robot, "get_state_observation", lambda: state.copy())
    send = Mock(side_effect=lambda action: action)
    monkeypatch.setattr(robot, "send_action", send)

    camera_sets = []
    for sequence in (20, 21):
        views = {
            role: np.full((2, 4, 3), sequence + index, dtype=np.uint8)
            for index, role in enumerate(CAMERA_ROLES)
        }
        frames = tuple(
            CameraFrame(role, csi, sequence, 1_000 * sequence, 4, 2, b"")
            for role, csi in zip(CAMERA_ROLES, config.camera_set.ids, strict=True)
        )
        batch = FrameSet(b"a" * 16, sequence, 100, 200, frames)
        camera_sets.append(CameraSet(batch, views, received_ns=20, received_unix_ns=30))
    monkeypatch.setattr(
        robot.camera_set, "next_set", Mock(side_effect=[None, camera_sets[0], None, camera_sets[1]])
    )

    teleop = Mock(spec=Teleoperator)
    teleop.name = "bi_pico4"
    teleop.get_action.return_value = state
    dataset = SimpleNamespace(
        fps=30,
        features={
            **hw_to_dataset_features(robot.observation_features, "observation", use_video=False),
            **hw_to_dataset_features(robot.action_features, "action"),
            **CAMERA_SET_FEATURES,
        },
        meta=SimpleNamespace(video_keys=[]),
        add_frame=Mock(),
    )
    clock = iter((0.0, 0.02, 0.04, 0.06, 0.08))
    monkeypatch.setattr(
        lerobot_record,
        "time",
        SimpleNamespace(perf_counter=lambda: next(clock), monotonic_ns=lambda: 10, time_ns=lambda: 40),
    )
    timer = SimpleNamespace(tick=Mock(), wait=Mock(), section=lambda _: nullcontext())

    lerobot_record.record_loop(
        robot,
        {"exit_early": False},
        50,
        *make_default_processors(),
        dataset=dataset,
        teleop=teleop,
        control_time_s=0.08,
        single_task="test",
        timer=timer,
    )

    assert send.call_count == 4
    assert dataset.add_frame.call_count == 2
    for call, camera_set in zip(dataset.add_frame.call_args_list, camera_sets, strict=True):
        row = call.args[0]
        assert row["tianji.camera_timing"][0] == camera_set.batch.sequence
        for role in CAMERA_ROLES:
            assert row[f"observation.images.{role}"] is camera_set.images[role]

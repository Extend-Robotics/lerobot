# SPDX-License-Identifier: Apache-2.0
"""Tianji matching, protocol, receiver and optional live GStreamer loopback tests."""

import csv
import json
import socket
import subprocess
import sys
import threading

import cv2
import numpy as np
import pytest

zmq = pytest.importorskip("zmq")

from lerobot.cameras.zmq import tianji_server as server  # noqa: E402
from lerobot.cameras.zmq.protocol import (  # noqa: E402
    CAMERA_ROLES,
    SET_TOPIC,
    CameraFrame,
    FrameSet,
    pack_frame_set,
    unpack_frame_set,
)
from lerobot.cameras.zmq.tianji_receiver import TianjiCameraReceiver, TianjiCameraSetConfig  # noqa: E402

JPEG = cv2.imencode(".jpg", np.zeros((16, 32, 3), dtype=np.uint8))[1].tobytes()


def streams():
    return [server.Stream(role, csi, 32, 16) for role, csi in zip(CAMERA_ROLES, (0, 4, 5), strict=True)]


def feed(stream, pts, jpeg=JPEG):
    assert stream.capture(pts)
    assert stream.start_encode(pts, 100)
    stream.finish_encode(pts, jpeg, 200)


def test_oldest_first_inclusive_skew_and_no_reuse():
    cameras = streams()
    head, left, right = cameras
    for pts in (1, 24, 50):
        feed(head, pts)
    feed(left, 20)
    feed(right, 35)
    matched = server.match_frames(cameras, 15, 0)
    assert [item.frame.pts_ns for item in matched] == [24, 20, 35]
    assert head.stats.unmatched == 1
    assert server.match_frames(cameras, 15, 0) is None
    feed(left, 51)
    feed(right, 52)
    assert [item.frame.sequence for item in server.match_frames(cameras, 15, 0)] == [3, 2, 2]


def test_missing_camera_overflow_expiry_and_recovery():
    cameras = streams()
    for cam in cameras[:2]:
        for pts in range(server.DEPTH + 1):
            feed(cam, pts)
        assert cam.stats.overflows == 1
    assert server.match_frames(cameras, 15, 10) is None
    assert [s.stats.expired for s in cameras] == [server.DEPTH, server.DEPTH, 0]
    for cam in cameras:
        feed(cam, 11)
    assert all(item.frame.pts_ns == 11 for item in server.match_frames(cameras, 15, 10))


def test_encoder_preserves_source_identity_and_rejects_bad_output():
    cam = streams()[0]
    assert cam.capture(1)  # Dropped before encode.
    assert not cam.capture(1)
    assert not cam.capture(None)
    feed(cam, 2, JPEG[:-2])
    assert cam.capture(3)
    assert cam.start_encode(3, 20)
    cam.finish_encode(99, JPEG, 40)  # Unknown output timestamp.
    feed(cam, 4)
    cam.finish_encode(3, JPEG, 210)  # Late completion cannot break queue order.
    assert cam.stats.encoding_errors == 2
    assert cam.stats.late == 3
    assert len(cam.ready) == 1
    assert cam.ready[0].frame.sequence == 6
    assert cam.ready[0].encode_ns == 100


def test_wire_roundtrip_and_invalid_messages():
    frames = tuple(CameraFrame(s.role, s.csi, 17, 123, 32, 16, JPEG) for s in streams())
    batch = FrameSet(b"a" * 16, 7, 1_700_000_000_000_000_000, 456, frames)
    message = pack_frame_set(batch)
    assert message.startswith(b"tianji\0LZS1")
    assert unpack_frame_set(message) == batch
    for bad in (
        b"prefix" + message,
        message[:30],
        message.replace(b"LZS1", b"LZS2", 1),
        message[:-1],
        message + b"extra",
        message[:-2] + b"xx",
    ):
        with pytest.raises(ValueError):
            unpack_frame_set(bad)
    with pytest.raises(ValueError):
        pack_frame_set(batch._replace(frames=frames[:2]))
    with pytest.raises(ValueError):
        pack_frame_set(batch._replace(frames=(*frames[:2], frames[2]._replace(csi_id=0))))


def test_receiver_rotates_all_camera_views_to_upright_rgb():
    frames = []
    expected = {}
    for index, stream in enumerate(streams()):
        bgr = np.zeros((16, 32, 3), dtype=np.uint8)
        bgr[:8, :16] = (30 + index * 40, 100, 200)
        ok, encoded = cv2.imencode(".jpg", bgr)
        assert ok
        frames.append(CameraFrame(stream.role, stream.csi, 17, 123, 32, 16, encoded.tobytes()))
        decoded_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        expected[stream.role] = decoded_bgr[::-1, ::-1, ::-1]

    receiver = TianjiCameraReceiver(TianjiCameraSetConfig(width=32, height=16))
    batch = FrameSet(b"a" * 16, 7, 1_700_000_000_000_000_000, 456, tuple(frames))
    images = receiver._decode(batch)

    assert images.keys() == expected.keys()
    for role in CAMERA_ROLES:
        np.testing.assert_array_equal(images[role], expected[role])


def test_jetson_pipeline_defaults_and_software_option():
    args = server.parse_args([])
    assert args.ids == [0, 4, 5]
    assert args.bind == "6.6.7.100"
    assert args.skew_ms == 15
    branch = server.branch(args, 4)
    assert "nvarguscamerasrc sensor-id=4 sensor-mode=0" in branch
    assert "format=NV12,width=2560,height=1984,framerate=30/1" in branch
    assert "nvvidconv ! video/x-raw(memory:NVMM),format=NV12,width=640,height=496" in branch
    assert "nvjpegenc name=enc_4 quality=85" in branch
    args = server.parse_args(
        [
            "--encoder",
            "jpegenc",
            "--width",
            "320",
            "--height",
            "248",
            "--fps",
            "50",
            "--sensor-mode",
            "-1",
            "--capture-width",
            "1920",
            "--capture-height",
            "1080",
        ]
    )
    branch = server.branch(args, 5)
    assert "sensor-id=5 sensor-mode=-1" in branch
    assert "format=NV12,width=1920,height=1080,framerate=50/1" in branch
    assert "video/x-raw,format=I420,width=320,height=248 ! jpegenc" in branch


@pytest.mark.parametrize(
    "args", [["--ids", "0", "4", "4"], ["--width", "641"], ["--skew-ms", "nan"], ["--quality", "101"]]
)
def test_invalid_options(args):
    with pytest.raises(SystemExit):
        server.parse_args(args)


@pytest.fixture
def gst():
    gi = pytest.importorskip("gi")
    try:
        gi.require_version("Gst", "1.0")
    except ValueError:
        pytest.skip("GStreamer introspection unavailable")
    from gi.repository import Gst

    Gst.init(None)
    if not all(
        Gst.ElementFactory.find(name) for name in ("videotestsrc", "videoconvert", "jpegenc", "appsink")
    ):
        pytest.skip("GStreamer test source, converter, encoder and appsink required")
    return Gst


def test_live_missing_input_times_out_without_readiness(gst, tmp_path, capsys):
    args = server.parse_args(["--test-pattern", "--timeout", "0.5", "--output", str(tmp_path)])
    capture = server.Capture(gst, args)
    upstream = capture.pipeline.get_by_name("raw_5").get_static_pad("sink").get_peer()
    upstream.add_probe(gst.PadProbeType.BUFFER, lambda *_: gst.PadProbeReturn.DROP)
    with (
        zmq.Context() as context,
        context.socket(zmq.PUB) as pub,
        pytest.raises(TimeoutError, match=r"CSI 5\) no input"),
    ):
        server.publish(capture, pub, args, threading.Event(), None)
    assert "Ready" not in capsys.readouterr().out
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["sets"] == 0
    assert report["cameras"]["head_camera"]["encoded"] > 0
    assert "CSI 5" in report["error"]
    assert capture.pipeline.get_state(0).state == gst.State.NULL


@pytest.mark.usefixtures("gst")
def test_live_loopback_and_restart(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with zmq.Context() as context, context.socket(zmq.SUB) as sub:
        sub.setsockopt(zmq.SUBSCRIBE, SET_TOPIC)
        sub.connect(f"tcp://127.0.0.1:{port}")
        previous = None
        for fps in (30, 50):
            output = tmp_path / str(fps)
            cmd = [
                sys.executable,
                server.__file__,
                "--test-pattern",
                "--fps",
                str(fps),
                "--port",
                str(port),
                "--output",
                str(output),
                "--timeout",
                "4",
                "--duration",
                "2",
            ]
            with subprocess.Popen(cmd) as process:
                try:
                    received = []
                    while len(received) < 5:
                        assert sub.poll(5000)
                        batch = unpack_frame_set(sub.recv())
                        assert not sub.getsockopt(zmq.RCVMORE)
                        if batch.session == previous:
                            continue  # In-flight messages from the previous publisher.
                        received.append(batch)
                        pts = [f.pts_ns for f in batch.frames]
                        assert max(pts) - min(pts) <= 15_000_000
                        for f in batch.frames:
                            image = cv2.imdecode(np.frombuffer(f.jpeg, np.uint8), cv2.IMREAD_COLOR)
                            assert image.shape == (f.height, f.width, 3) == (496, 640, 3)
                finally:
                    process.terminate()
                    process.wait(timeout=5)
                assert process.returncode == 0
            previous = received[0].session
            assert all(batch.session == previous for batch in received)
            assert [b.sequence for b in received] == list(
                range(received[0].sequence, received[0].sequence + 5)
            )
            for first, last in zip(received[0].frames, received[-1].frames, strict=True):
                elapsed = last.pts_ns - first.pts_ns
                expected = (last.sequence - first.sequence) * 1e9 / fps
                assert elapsed == pytest.approx(expected, abs=1)
            report = json.loads((output / "report.json").read_text())
            assert report["session"] == previous.hex()
            assert report["requested_fps"] == fps
            assert len(list(output.glob("*.jpg"))) == 3
            with (output / "sets.csv").open() as file:
                rows = list(csv.DictReader(file))
            assert len(rows) == report["sets"]
            assert rows[0]["set"] == "1"

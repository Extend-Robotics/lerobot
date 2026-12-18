# SPDX-License-Identifier: Apache-2.0
"""Publish matched Tianji head and wrist JPEGs. Run this file directly on vision.

Use the Jetson system Python with PyGObject and pyzmq. Keep protocol.py beside
this file. Initialize the cameras after boot and stop Apex Camera before use.
The default CSI order is provisional. Verify the samples before using a policy.
"""

import argparse
import csv
import json
import math
import signal
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NamedTuple
from uuid import uuid4

import zmq

if __package__:
    from .protocol import CAMERA_ROLES, CameraFrame, FrameSet, pack_frame_set, valid_jpeg_envelope
else:  # Standalone Jetson deployment without LeRobot or PyTorch.
    from protocol import CAMERA_ROLES, CameraFrame, FrameSet, pack_frame_set, valid_jpeg_envelope

DEPTH = 4


@dataclass
class Counters:
    captured: int = 0
    encoded: int = 0
    encode_ns: int = 0
    max_encode_ns: int = 0
    queue_overruns: int = 0
    overflows: int = 0
    late: int = 0
    encoding_errors: int = 0
    unmatched: int = 0
    expired: int = 0


class Encoded(NamedTuple):
    frame: CameraFrame
    encode_ns: int


class Stream:
    """Track source sequences across the leaky raw queue and the JPEG encoder."""

    def __init__(self, role: str, csi: int, width: int, height: int):
        self.role, self.csi = role, csi
        self.width, self.height = width, height
        self.stats = Counters()
        self.last_pts = -1
        self.last_encoded_pts = -1
        self.last_output_ns: int | None = None
        self.raw: dict[int, int] = {}
        self.encoding: dict[int, tuple[int, int]] = {}
        self.ready: deque[Encoded] = deque()

    def capture(self, pts: int | None) -> bool:
        self.stats.captured += 1
        if pts is None or pts <= self.last_pts:
            self.stats.late += 1
            return False
        self.last_pts = pts
        # At most DEPTH queued buffers plus one in resize and one entering the queue.
        if len(self.raw) >= DEPTH + 2:
            del self.raw[next(iter(self.raw))]
        self.raw[pts] = self.stats.captured
        return True

    def start_encode(self, pts: int | None, now: int) -> bool:
        if pts is None or pts not in self.raw:
            self.stats.encoding_errors += 1
            return False
        if len(self.encoding) >= DEPTH:
            del self.encoding[next(iter(self.encoding))]
            self.stats.encoding_errors += 1
        self.encoding[pts] = self.raw.pop(pts), now
        return True

    def finish_encode(self, pts: int | None, jpeg: bytes, now: int) -> None:
        # Never pair by callback order. A dropped input must not shift subsequent frames.
        if pts is None or pts not in self.encoding:
            self.stats.encoding_errors += 1
            return
        sequence, start = self.encoding.pop(pts)
        if pts <= self.last_encoded_pts:
            self.stats.late += 1
            return
        if not valid_jpeg_envelope(jpeg):
            self.stats.encoding_errors += 1
            return
        self.last_encoded_pts = pts
        self.last_output_ns = now
        elapsed = now - start
        self.stats.encoded += 1
        self.stats.encode_ns += elapsed
        self.stats.max_encode_ns = max(self.stats.max_encode_ns, elapsed)
        if len(self.ready) == DEPTH:
            self.ready.popleft()
            self.stats.overflows += 1
        frame = CameraFrame(self.role, self.csi, sequence, pts, self.width, self.height, jpeg)
        self.ready.append(Encoded(frame, elapsed))

    def status(self, now_ns: int) -> str:
        if not self.stats.captured:
            state = "no input"
        elif self.last_output_ns is None:
            state = "no valid JPEG"
        else:
            state = f"last JPEG {(now_ns - self.last_output_ns) / 1e9:.2f}s ago"
        return f"{self.role} (CSI {self.csi}) {state}"


def match_frames(streams: list[Stream], skew_ns: int, cutoff_ns: int) -> tuple[Encoded, ...] | None:
    """Consume one ordered set, discarding expired and provably unmatchable frames."""
    for stream in streams:
        while stream.ready and stream.ready[0].frame.pts_ns < cutoff_ns:
            stream.ready.popleft()
            stream.stats.expired += 1

    while all(s.ready for s in streams):
        oldest = min(streams, key=lambda s: s.ready[0].frame.pts_ns)
        if max(s.ready[0].frame.pts_ns for s in streams) - oldest.ready[0].frame.pts_ns <= skew_ns:
            return tuple(s.ready.popleft() for s in streams)
        oldest.ready.popleft()
        oldest.stats.unmatched += 1
    return None


def branch(args: argparse.Namespace, csi: int) -> str:
    if args.test_pattern:
        source = f"videotestsrc is-live=true pattern={args.ids.index(csi)} ! video/x-raw"
        resize = "videoconvert ! video/x-raw,format=I420"
    else:
        source = (
            f"nvarguscamerasrc sensor-id={csi} sensor-mode={args.sensor_mode} ! "
            f"video/x-raw(memory:NVMM),format=NV12,width={args.capture_width},height={args.capture_height}"
        )
        caps = (
            "video/x-raw(memory:NVMM),format=NV12"
            if args.encoder == "nvjpegenc"
            else "video/x-raw,format=I420"
        )
        resize = f"nvvidconv ! {caps}"
    return (
        f"{source},framerate={args.fps}/1 ! queue name=raw_{csi} leaky=downstream max-size-buffers={DEPTH} "
        f"max-size-bytes=0 max-size-time=0 ! {resize},width={args.width},height={args.height} ! "
        f"{args.encoder} name=enc_{csi} quality={args.quality} ! "
        f"appsink name=sink_{csi} sync=false async=false emit-signals=true "
        "max-buffers=1 drop=true enable-last-sample=false"
    )


class Capture:
    """One pipeline clock. Streaming threads only update bounded per-input state."""

    def __init__(self, gst: Any, args: argparse.Namespace):
        self.gst = gst
        self.lock = threading.Lock()
        self.changed = threading.Event()
        self.streams = [
            Stream(role, csi, args.width, args.height)
            for role, csi in zip(CAMERA_ROLES, args.ids, strict=True)
        ]
        self.pipeline = gst.parse_launch(" ".join(branch(args, csi) for csi in args.ids))
        for stream in self.streams:
            queue = self.pipeline.get_by_name(f"raw_{stream.csi}")
            encoder = self.pipeline.get_by_name(f"enc_{stream.csi}")
            sink = self.pipeline.get_by_name(f"sink_{stream.csi}")
            queue.connect("overrun", self._overrun, stream)
            for element, raw in ((queue, True), (encoder, False)):
                element.get_static_pad("sink").add_probe(gst.PadProbeType.BUFFER, self._probe, stream, raw)
            sink.connect("new-sample", self._sample, stream)

    def _overrun(self, queue: Any, stream: Stream) -> None:
        with self.lock:
            stream.stats.queue_overruns += 1

    def _running_time(self, segment: Any, buffer: Any) -> int | None:
        if segment is None or buffer.pts == self.gst.CLOCK_TIME_NONE:
            return None
        pts = segment.to_running_time(self.gst.Format.TIME, buffer.pts)
        return None if pts == self.gst.CLOCK_TIME_NONE else pts

    def _probe(self, pad: Any, info: Any, stream: Stream, raw: bool) -> Any:
        event = pad.get_sticky_event(self.gst.EventType.SEGMENT, 0)
        pts = self._running_time(event.parse_segment() if event else None, info.get_buffer())
        with self.lock:
            keep = stream.capture(pts) if raw else stream.start_encode(pts, time.monotonic_ns())
        return self.gst.PadProbeReturn.OK if keep else self.gst.PadProbeReturn.DROP

    def _sample(self, sink: Any, stream: Stream) -> Any:
        now = time.monotonic_ns()
        sample = sink.emit("pull-sample")
        if sample is None:
            return self.gst.FlowReturn.EOS
        buffer = sample.get_buffer()
        pts = self._running_time(sample.get_segment(), buffer)
        jpeg = buffer.extract_dup(0, buffer.get_size())
        with self.lock:
            stream.finish_encode(pts, jpeg, now)
        self.changed.set()
        return self.gst.FlowReturn.OK


def publish(
    capture: Capture, socket: zmq.Socket, args: argparse.Namespace, stop: threading.Event, log: Any
) -> None:
    gst, pipeline = capture.gst, capture.pipeline
    bus = pipeline.get_bus()
    session = uuid4().bytes
    sequence = 0
    total_bytes = 0
    skew_ns = int(args.skew_ms * gst.MSECOND)
    expiry_ns = int(args.expiry_ms * gst.MSECOND)
    pipeline_start = started = last_set = time.monotonic()
    failure = None
    next_report = started + 5
    if log:
        log.writerow(
            ["set", "publish_ns", "running_ns", "spread_ns", "bytes"]
            + [f"{s.role}_{key}" for s in capture.streams for key in ("seq", "pts_ns", "encode_ns", "bytes")]
        )
    try:
        if pipeline.set_state(gst.State.PLAYING) == gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Could not start camera pipeline")
        while not stop.is_set():
            capture.changed.wait(0.05)
            capture.changed.clear()
            message = bus.pop_filtered(gst.MessageType.ERROR | gst.MessageType.EOS)
            if message is not None:
                if message.type == gst.MessageType.ERROR:
                    error, debug = message.parse_error()
                    raise RuntimeError(f"{message.src.get_name()}: {error.message}\n{debug}")
                raise RuntimeError("Camera stream ended")
            now = time.monotonic()
            if sequence and args.duration and now - started >= args.duration:
                break
            if now - last_set >= args.timeout:
                with capture.lock:
                    now_ns = time.monotonic_ns()
                    status = ", ".join(s.status(now_ns) for s in capture.streams)
                raise TimeoutError(f"No complete set for {args.timeout:g}s. {status}")
            if now >= next_report:
                print(
                    f"{sequence} sets, {(sequence / (now - started)):.2f} sets/s, "
                    f"{total_bytes * 8e-6 / (now - started):.2f} Mbit/s",
                    flush=True,
                )
                next_report = now + 5
            # Check the bus and deadlines even when all three queues stay full.
            for _ in range(DEPTH):
                with capture.lock:
                    running_ns = pipeline.get_current_running_time()
                    publish_ns = time.time_ns()
                    if running_ns == gst.CLOCK_TIME_NONE or stop.is_set():
                        break
                    matched = match_frames(capture.streams, skew_ns, running_ns - expiry_ns)
                if matched is None:
                    break
                frames = tuple(item.frame for item in matched)
                sequence += 1
                data = pack_frame_set(FrameSet(session, sequence, publish_ns, running_ns, frames))
                socket.send(data, zmq.NOBLOCK)
                total_bytes += len(data)
                last_set = time.monotonic()
                if sequence == 1:
                    started = last_set
                    next_report = started + 5
                    print(f"Ready on tcp://{args.bind}:{args.port} session={session.hex()}", flush=True)
                    if args.output:
                        for f in frames:
                            (args.output / f"{f.role}-csi-{f.csi_id}.jpg").write_bytes(f.jpeg)
                if log:
                    pts = [f.pts_ns for f in frames]
                    log.writerow(
                        [sequence, publish_ns, running_ns, max(pts) - min(pts), len(data)]
                        + [
                            value
                            for f, elapsed in matched
                            for value in (f.sequence, f.pts_ns, elapsed, len(f.jpeg))
                        ]
                    )
    except Exception as error:
        failure = str(error)
        raise
    finally:
        ended = time.monotonic()
        elapsed = ended - started
        pipeline_seconds = ended - pipeline_start
        pipeline.set_state(gst.State.NULL)
        report = {
            "session": session.hex(),
            "error": failure,
            "requested_fps": args.fps,
            "capture_width": args.width if args.test_pattern else args.capture_width,
            "capture_height": args.height if args.test_pattern else args.capture_height,
            "sensor_mode": None if args.test_pattern else args.sensor_mode,
            "encoder": args.encoder,
            "quality": args.quality,
            "width": args.width,
            "height": args.height,
            "skew_ms": args.skew_ms,
            "expiry_ms": args.expiry_ms,
            "test_pattern": args.test_pattern,
            "sets": sequence,
            "bytes": total_bytes,
            "seconds": elapsed,
            "sets_per_second": sequence / elapsed if elapsed else 0,
            "pipeline_seconds": pipeline_seconds,
            "cameras": {
                s.role: {
                    "csi": s.csi,
                    "capture_fps": s.stats.captured / pipeline_seconds,
                    "encode_fps": s.stats.encoded / pipeline_seconds,
                    **asdict(s.stats),
                }
                for s in capture.streams
            },
        }
        print(json.dumps(report), flush=True)
        if args.output:
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=int, nargs=3, default=[0, 4, 5], metavar=("HEAD", "LEFT", "RIGHT"))
    parser.add_argument("--bind", help="Local IPv4 address (default 6.6.7.100, loopback for test pattern)")
    parser.add_argument("--port", type=int, default=5556)
    parser.add_argument("--fps", type=int, default=30, help="Requested FPS for each camera (default 30)")
    parser.add_argument("--capture-width", type=int, default=2560, help="Argus input width (default 2560)")
    parser.add_argument("--capture-height", type=int, default=1984, help="Argus input height (default 1984)")
    parser.add_argument(
        "--sensor-mode", type=int, default=0, help="Argus mode index, or -1 for auto selection"
    )
    parser.add_argument("--width", type=int, default=640, help="JPEG output width (default 640)")
    parser.add_argument("--height", type=int, default=496, help="JPEG output height (default 496)")
    parser.add_argument("--quality", type=int, default=85)
    parser.add_argument("--encoder", choices=("nvjpegenc", "jpegenc"))
    parser.add_argument("--skew-ms", type=float, default=15)
    parser.add_argument(
        "--expiry-ms", type=float, default=150, help="Drop frames older than this pipeline age"
    )
    parser.add_argument(
        "--timeout", type=float, default=30, help="Fail after this many seconds without a set"
    )
    parser.add_argument("--duration", type=float, help="Stop this many seconds after the first set")
    parser.add_argument("--output", type=Path, help="New directory for samples, sets.csv and report.json")
    parser.add_argument("--test-pattern", action="store_true", help="Use three software test sources")
    args = parser.parse_args(argv)
    if len(set(args.ids)) != 3 or min(args.ids) < 0 or max(args.ids) > 255:
        parser.error("Supply three distinct CSI IDs in 0..255")
    dimensions = (args.width, args.height, args.capture_width, args.capture_height)
    if any(v % 2 or not 2 <= v <= 65534 for v in dimensions):
        parser.error("Dimensions must be positive even values up to 65534")
    if not 1 <= args.fps <= 2**31 - 1 or not -1 <= args.sensor_mode <= 255:
        parser.error("FPS must be a positive GStreamer integer and sensor mode in -1..255")
    if not 1 <= args.quality <= 100 or not 1 <= args.port <= 65535:
        parser.error("Quality must be in 1..100 and port in 1..65535")
    timings = (args.skew_ms, args.expiry_ms, args.timeout, args.duration)
    if any(v is not None and (not math.isfinite(v) or v <= 0) for v in timings):
        parser.error("Timing options must be finite and positive")
    if args.test_pattern and args.encoder == "nvjpegenc":
        parser.error("Test patterns use jpegenc")
    args.encoder = args.encoder or ("jpegenc" if args.test_pattern else "nvjpegenc")
    args.bind = args.bind or ("127.0.0.1" if args.test_pattern else "6.6.7.100")
    return args


def main() -> None:
    args = parse_args()
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    capture = Capture(Gst, args)
    with zmq.Context() as context, context.socket(zmq.PUB) as socket:
        socket.setsockopt(zmq.SNDHWM, DEPTH)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(f"tcp://{args.bind}:{args.port}")
        if args.output:
            args.output.mkdir(parents=True)
            with (args.output / "sets.csv").open("w", newline="") as file:
                publish(capture, socket, args, stop, csv.writer(file))
        else:
            publish(capture, socket, args, stop, None)


if __name__ == "__main__":
    main()

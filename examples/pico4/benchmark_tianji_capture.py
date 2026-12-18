# SPDX-License-Identifier: Apache-2.0
"""Measure three native Argus streams on the Tianji onboard computer.

Run with Apex Camera stopped and the Gento cameras initialized. Use the system
Python for the Jetson's GStreamer bindings. The optional JPEGs are captured
before the timed run so image encoding does not affect its measurements.
"""

import argparse
import csv
import json
import math
import statistics
import subprocess
import time
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

CAPS = "video/x-raw(memory:NVMM),width=2560,height=1984,format=NV12,framerate=30/1"


class Frame(NamedTuple):
    arrival_ns: int
    pts_ns: int | None
    source_offset: int | None


def capture_sample(camera_id: int, output: Path) -> None:
    pattern = output / f"csi-{camera_id}-%02d.jpg"
    command = [
        "timeout",
        "--kill-after=3s",
        "15s",
        "gst-launch-1.0",
        "-q",
        "nvarguscamerasrc",
        f"sensor-id={camera_id}",
        "sensor-mode=0",
        "num-buffers=5",
        "!",
        CAPS,
        "!",
        "nvjpegenc",
        "!",
        "multifilesink",
        "max-files=1",
        f"location={pattern}",
    ]
    result = subprocess.run(command, check=False)
    sample = output / f"csi-{camera_id}-04.jpg"
    if result.returncode == 0 and sample.is_file() and sample.stat().st_size > 0:
        print(f"CSI {camera_id} sample saved to {sample}", flush=True)
    else:
        print(f"CSI {camera_id} sample failed, exit status {result.returncode}", flush=True)


def build_pipeline(camera_ids: list[int]) -> Gst.Pipeline:
    branches = (
        f"nvarguscamerasrc sensor-id={camera_id} sensor-mode=0 ! {CAPS} ! "
        f"fakesink name=sink_{camera_id} sync=false async=false enable-last-sample=false signal-handoffs=true"
        for camera_id in camera_ids
    )
    return Gst.parse_launch(" ".join(branches))


def on_frame(sink, buffer: Gst.Buffer, pad: Gst.Pad, frames: list[Frame]) -> None:
    arrival = time.monotonic_ns()
    event = pad.get_sticky_event(Gst.EventType.SEGMENT, 0)
    pts = Gst.CLOCK_TIME_NONE
    if event is not None and buffer.pts != Gst.CLOCK_TIME_NONE:
        pts = event.parse_segment().to_running_time(Gst.Format.TIME, buffer.pts)
    offset = buffer.offset
    frames.append(
        Frame(
            arrival,
            None if pts == Gst.CLOCK_TIME_NONE else pts,
            None if offset == Gst.BUFFER_OFFSET_NONE else offset,
        )
    )


def capture(args, frames: dict[int, list[Frame]]) -> tuple[int, int, str | None]:
    pipeline = build_pipeline(args.ids)
    for camera_id, timings in frames.items():
        pipeline.get_by_name(f"sink_{camera_id}").connect("handoff", on_frame, timings)
    bus = pipeline.get_bus()
    started = time.monotonic_ns()
    start = started
    now = started
    end = None
    try:
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("GStreamer could not start the capture pipeline")
        while True:
            message = bus.timed_pop_filtered(100 * Gst.MSECOND, Gst.MessageType.ERROR | Gst.MessageType.EOS)
            now = time.monotonic_ns()
            if message is not None:
                if message.type == Gst.MessageType.ERROR:
                    error, debug = message.parse_error()
                    raise RuntimeError(f"{message.src.get_name()}: {error.message}\n{debug}")
                raise RuntimeError("A camera stream ended")
            if end is not None:
                if now >= end:
                    return start, end, None
            elif all(frames.values()):
                start = now + int(args.warmup * Gst.SECOND)
                end = start + int(args.duration * Gst.SECOND)
                print(
                    f"All three cameras are streaming. Measuring for {args.duration:g}s "
                    f"after {args.warmup:g}s of warmup.",
                    flush=True,
                )
            elif now - started >= args.startup_timeout * Gst.SECOND:
                missing = [camera_id for camera_id, timings in frames.items() if not timings]
                raise RuntimeError(f"No frames from CSI {missing} within {args.startup_timeout:g}s")
    except (RuntimeError, KeyboardInterrupt) as error:
        return start, max(now, start), str(error) or "Interrupted"
    finally:
        pipeline.set_state(Gst.State.NULL)


def gap_stats(timestamps: list[int]) -> dict[str, float | None]:
    gaps = sorted((b - a) / Gst.MSECOND for a, b in pairwise(timestamps))
    return {
        "median_ms": statistics.median(gaps) if gaps else None,
        "p99_ms": gaps[math.ceil(0.99 * len(gaps)) - 1] if gaps else None,
        "max_ms": gaps[-1] if gaps else None,
    }


def match_frames(streams: list[list[int]], max_skew_ns: int) -> int:
    """Count complete timestamp sets, consuming each camera frame at most once."""
    positions = [0] * len(streams)
    matched = 0
    while all(position < len(stream) for position, stream in zip(positions, streams, strict=True)):
        timestamps = [stream[position] for position, stream in zip(positions, streams, strict=True)]
        earliest = min(timestamps)
        if max(timestamps) - earliest <= max_skew_ns:
            matched += 1
            positions = [position + 1 for position in positions]
        else:
            positions[timestamps.index(earliest)] += 1
    return matched


def save_results(
    args, output: Path, frames: dict[int, list[Frame]], start: int, end: int, error: str | None
) -> dict:
    report = {"duration_s": (end - start) / Gst.SECOND, "error": error, "cameras": {}}
    streams = []
    with (output / "frames.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["camera_id", "frame_index", "arrival_monotonic_ns", "pipeline_pts_ns", "buffer_offset"]
        )
        for camera_id, timings in frames.items():
            writer.writerows((camera_id, index, *frame) for index, frame in enumerate(timings, 1))
            window = [frame for frame in timings if start <= frame.arrival_ns < end]
            pts = [frame.pts_ns for frame in window if frame.pts_ns is not None]
            pts_ordered = all(right > left for left, right in pairwise(pts))
            arrival_times = [frame.arrival_ns for frame in window]
            arrival_gaps = gap_stats(arrival_times)
            silence = max(gap_stats([start, *arrival_times, end])["max_ms"], 0)
            fps = len(window) / report["duration_s"] if report["duration_s"] else None
            report["cameras"][str(camera_id)] = {
                "frames": len(window),
                "received_fps": fps,
                "arrival_gaps": arrival_gaps,
                "max_silence_ms": silence,
                "pipeline_pts_gaps": gap_stats(pts),
                "missing_pts": len(window) - len(pts),
                "pts_strictly_increasing": pts_ordered,
            }
            if pts and len(pts) == len(window) and pts_ordered:
                streams.append(pts)
            fps_text = f"{fps:.2f} FPS" if fps is not None else "no measurement window"
            print(f"CSI {camera_id}: {len(window)} frames, {fps_text}, longest silence {silence:.1f} ms")
    report["pts_match_max_skew_ms"] = args.skew_ms
    report["pts_matched_sets"] = (
        match_frames(streams, int(args.skew_ms * Gst.MSECOND)) if len(streams) == len(frames) else None
    )
    if report["pts_matched_sets"] is not None:
        print(f"Sets with pipeline PTS within {args.skew_ms:g} ms: {report['pts_matched_sets']}")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=int, nargs=3, required=True, help="The three Argus CSI IDs")
    parser.add_argument("--duration", type=float, default=600, help="Measurement seconds")
    parser.add_argument(
        "--startup-timeout", type=float, default=30, help="Seconds to wait for all three cameras"
    )
    parser.add_argument("--warmup", type=float, default=5, help="Seconds to discard after all cameras start")
    parser.add_argument(
        "--skew-ms", type=float, default=10, help="Tolerance for grouping pipeline timestamps"
    )
    parser.add_argument("--samples", action="store_true", help="Save a JPEG per camera before the timed run")
    parser.add_argument("--output", type=Path, help="New directory for timing and sample files")
    args = parser.parse_args()
    if len(set(args.ids)) != 3 or min(args.ids) < 0:
        parser.error("--ids needs three distinct nonnegative camera IDs")
    if not all(math.isfinite(v) and v > 0 for v in (args.duration, args.startup_timeout, args.skew_ms)):
        parser.error("duration, startup timeout and skew must be positive and finite")
    if not math.isfinite(args.warmup) or args.warmup < 0:
        parser.error("warmup must be nonnegative and finite")
    Gst.init(None)
    if Gst.ElementFactory.find("nvarguscamerasrc") is None:
        parser.error("nvarguscamerasrc is unavailable. Run this on the Tianji onboard computer")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")  # noqa: UP017 (Jetson Python 3.10)
    output = args.output or Path(f"tianji_capture_{run_id}")
    output.mkdir(parents=True)
    print(f"Saving results to {output.resolve()}", flush=True)
    if args.samples:
        for camera_id in args.ids:
            capture_sample(camera_id, output)
    frames = {camera_id: [] for camera_id in args.ids}
    start, end, error = capture(args, frames)
    save_results(args, output, frames, start, end, error)
    if error:
        print(error)
    return int(error is not None)


if __name__ == "__main__":
    raise SystemExit(main())

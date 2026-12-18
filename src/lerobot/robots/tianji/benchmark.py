"""Benchmark both Tianji arms' Ethernet feedback through the Marvin SDK without commanding motion."""

import argparse
import json
from itertools import pairwise
from math import ceil, isfinite
from pathlib import Path
from socket import gethostbyname
from time import monotonic_ns, sleep

from ._sdk.fx_robot import Marvin_Robot
from ._sdk.structure_data import DCSS

NS_PER_SECOND = 1_000_000_000
NS_PER_MS = 1_000_000
ARMS = ("left", "right")


def _interval_stats(timestamps: list[int]) -> dict[str, float | int | None]:
    gaps = sorted((after - before) / NS_PER_MS for before, after in pairwise(timestamps))

    def percentile(fraction: float) -> float | None:
        return gaps[ceil(len(gaps) * fraction) - 1] if gaps else None

    return {
        "p50_ms": percentile(0.5),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "max_ms": percentile(1.0),
        "gaps_over_100_ms": sum(gap > 100 for gap in gaps),
        "gaps_over_250_ms": sum(gap > 250 for gap in gaps),
    }


def _measure(sdk: Marvin_Robot, *, duration_ns: int, period_ns: int, poll_ns: int) -> dict:
    buffer = DCSS()
    last_serial = dict.fromkeys(ARMS, 0)
    if sdk.read_feedback_buffer(buffer):
        last_serial.update(zip(ARMS, (output.m_OutFrameSerial for output in buffer.m_Out), strict=True))
    frames: dict[str, list[int]] = {arm: [] for arm in ARMS}
    polls: list[int] = []
    queued = rejected = missed = read_failures = 0

    start = next_request = monotonic_ns()
    end = start + duration_ns
    while (now := monotonic_ns()) < end:
        if now >= next_request:
            # Skip past deadlines to avoid sending a burst after a scheduling delay.
            skipped = (now - next_request) // period_ns
            missed += skipped
            next_request += (skipped + 1) * period_ns
            if sdk.request_feedback():
                queued += 1
            else:
                rejected += 1

        polls.append(monotonic_ns())
        if sdk.read_feedback_buffer(buffer):
            observed = monotonic_ns()
            if observed >= end:
                break
            for arm, output in zip(ARMS, buffer.m_Out, strict=True):
                serial = output.m_OutFrameSerial
                # An unchanged zero is the initial empty buffer. A change to zero can be a wrap.
                if serial != last_serial[arm]:
                    frames[arm].append(observed)
                    last_serial[arm] = serial
        else:
            read_failures += 1

        wake_at = min(end, now + poll_ns, next_request)
        if (remaining := wake_at - monotonic_ns()) > 0:
            sleep(remaining / NS_PER_SECOND)

    missed += max(0, (end - 1 - next_request) // period_ns + 1)
    duration_s = duration_ns / NS_PER_SECOND
    return {
        "duration_s": duration_s,
        "requests_queued": queued,
        "requests_rejected_by_sdk": rejected,
        "request_slots_missed": missed,
        "buffer_read_failures": read_failures,
        "host_poll_intervals": _interval_stats(polls),
        "arms": {
            arm: {
                "fresh_frames": len(timestamps),
                "observed_frame_rate_hz": len(timestamps) / duration_s,
                "feedback_intervals": _interval_stats(timestamps),
                "longest_silence_ms": max(b - a for a, b in pairwise([start, *timestamps, end])) / NS_PER_MS,
            }
            for arm, timestamps in frames.items()
        },
    }


def _print_summary(report: dict) -> None:
    def format_ms(value: float | None) -> str:
        return f"{value:.2f}" if value is not None else "n/a"

    print(f"SDK connection time {report['connect_ms']:.2f} ms")
    print(
        f"Feedback requests  queued {report['requests_queued']}  SDK rejected {report['requests_rejected_by_sdk']}  "
        f"missed slots {report['request_slots_missed']}  buffer read failures {report['buffer_read_failures']}"
    )
    host = report["host_poll_intervals"]
    print(f"Host poll intervals (ms)  p95 {format_ms(host['p95_ms'])}  max {format_ms(host['max_ms'])}")
    for arm, stats in report["arms"].items():
        gaps = stats["feedback_intervals"]
        print(f"{arm} arm  fresh frames {stats['fresh_frames']} ({stats['observed_frame_rate_hz']:.1f} Hz)")
        print(
            f"  Feedback intervals (ms)  p50 {format_ms(gaps['p50_ms'])}  p95 {format_ms(gaps['p95_ms'])}  "
            f"p99 {format_ms(gaps['p99_ms'])}  max {format_ms(gaps['max_ms'])}"
        )
        print(
            f"  Gaps >100 ms: {gaps['gaps_over_100_ms']}  >250 ms: {gaps['gaps_over_250_ms']}  "
            f"longest silence {stats['longest_silence_ms']:.2f} ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "One request covers both arms. Frames are counted when an arm's serial changes in the SDK's "
            "latest buffer, so the observed rate is limited by polling. "
            "Close other Marvin SDK clients before running."
        ),
    )
    parser.add_argument("--robot-ip", default="6.6.7.190", help="Cabinet hostname or IPv4 address")
    parser.add_argument("--seconds", type=float, default=30.0, help="Measurement window (default 30)")
    parser.add_argument(
        "--rate-hz", type=float, default=100.0, help="Feedback requests per second (default 50)"
    )
    parser.add_argument(
        "--poll-ms", type=float, default=1.0, help="Maximum requested sleep between polls (default 1)"
    )
    parser.add_argument("--json-output", type=Path, help="Write statistics to a new JSON file")
    args = parser.parse_args()

    duration_ns = args.seconds * NS_PER_SECOND
    poll_ns = args.poll_ms * NS_PER_MS
    for flag, value in (("--seconds", duration_ns), ("--poll-ms", poll_ns)):
        if not isfinite(value) or value < 1:
            parser.error(f"{flag} must represent a finite interval of at least one nanosecond")
    if not 0 < args.rate_hz <= 1000 or not isfinite(NS_PER_SECOND / args.rate_hz):
        parser.error(
            "--rate-hz must be positive and at most 1000 (the SDK processes sends every millisecond)"
        )

    try:
        robot_ip = gethostbyname(args.robot_ip)
        print(
            f"Requesting arm feedback at {args.rate_hz:g} Hz for {args.seconds:g} s from {robot_ip}",
            flush=True,
        )
        sdk = Marvin_Robot()
        connect_start = monotonic_ns()
        if sdk.connect(robot_ip) != 1:
            raise ConnectionError(f"Marvin SDK could not connect to {robot_ip}")
        try:
            connect_ms = (monotonic_ns() - connect_start) / NS_PER_MS
            report = _measure(
                sdk,
                duration_ns=round(duration_ns),
                period_ns=round(NS_PER_SECOND / args.rate_hz),
                poll_ns=round(poll_ns),
            )
        finally:
            sdk.release_robot()

        report.update(
            robot_ip=robot_ip,
            connect_ms=connect_ms,
            request_rate_hz=args.rate_hz,
            poll_interval_ms=args.poll_ms,
        )
        _print_summary(report)
        if args.json_output is not None:
            with args.json_output.open("x") as output:
                json.dump(report, output, indent=2)
                output.write("\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Tianji connection benchmark failed: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130)
    if any(stats["fresh_frames"] == 0 for stats in report["arms"].values()):
        parser.exit(1, "At least one arm provided no fresh feedback.\n")


if __name__ == "__main__":
    main()

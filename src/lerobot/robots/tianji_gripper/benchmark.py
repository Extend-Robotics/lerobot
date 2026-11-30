"""Measure DM4310 status communication through the Marvin SDK without commanding motion."""

import argparse
import json
from collections import Counter
from itertools import pairwise
from math import ceil, isfinite
from pathlib import Path
from time import monotonic_ns, sleep

from .sdk_state import DM_STATUS_REQUEST, Dm4310StateReader, Side, open_dm4310_reader

NS_PER_SECOND = 1_000_000_000
NS_PER_MS = 1_000_000


def _interval_stats(timestamps: list[int]) -> dict[str, float | int | None]:
    gaps = sorted((after - before) / NS_PER_MS for before, after in pairwise(timestamps))

    def percentile(percent: float) -> float | None:
        return gaps[ceil(len(gaps) * percent) - 1] if gaps else None

    return {
        "samples": len(gaps),
        "p50_ms": percentile(0.5),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "max_ms": percentile(1.0),
        "gaps_over_100_ms": sum(gap > 100 for gap in gaps),
        "gaps_over_250_ms": sum(gap > 250 for gap in gaps),
    }


def _measure(
    reader: Dm4310StateReader,
    motor_ids: dict[Side, int],
    *,
    duration_s: float,
    rate_hz: float,
    poll_ms: float,
    stagger: bool,
) -> dict:
    period_ns = round(NS_PER_SECOND / rate_hz)
    poll_ns = round(poll_ms * NS_PER_MS)
    duration_ns = round(duration_s * NS_PER_SECOND)
    packets = {side: DM_STATUS_REQUEST.pack(0x7FF, motor_id, 0xCC) for side, motor_id in motor_ids.items()}
    replies: dict[Side, list[int]] = {side: [] for side in motor_ids}
    statuses: dict[Side, Counter[int]] = {side: Counter() for side in motor_ids}
    queued = dict.fromkeys(motor_ids, 0)
    rejected = dict.fromkeys(motor_ids, 0)
    skipped = dict.fromkeys(motor_ids, 0)
    polls: list[int] = []

    start = monotonic_ns()
    end = start + duration_ns
    next_request = {
        side: start + (index * period_ns // 2 if stagger else 0) for index, side in enumerate(motor_ids)
    }
    while (now := monotonic_ns()) < end:
        polls.append(now)
        for side, packet in packets.items():
            if now >= next_request[side]:
                # Skip missed slots rather than sending a burst after a scheduling delay.
                missed = (now - next_request[side]) // period_ns
                skipped[side] += missed
                next_request[side] += (missed + 1) * period_ns
                if reader._try_send_frame(side, packet):
                    queued[side] += 1
                else:
                    rejected[side] += 1
            for _ in range(32):
                if (state := reader._receive_state(side)) is None:
                    break
                observed = monotonic_ns()
                if observed >= end:
                    break
                replies[side].append(observed)
                statuses[side][int(state["status_code"])] += 1

        wake_at = min(end, now + poll_ns, *next_request.values())
        if (remaining := wake_at - monotonic_ns()) > 0:
            sleep(remaining / NS_PER_SECOND)

    grippers = {}
    for side, motor_id in motor_ids.items():
        # Include unserved slots at the end if the workstation woke after the window closed.
        skipped[side] += max(0, (end - 1 - next_request[side]) // period_ns + 1)
        timestamps = replies[side]
        grippers[side] = {
            "motor_id": motor_id,
            "requests_queued": queued[side],
            "requests_rejected_by_sdk": rejected[side],
            "request_slots_missed": skipped[side],
            "replies": len(timestamps),
            "reply_rate_hz": len(timestamps) / duration_s,
            "replies_per_queued_request": len(timestamps) / queued[side] if queued[side] else None,
            "reply_intervals": _interval_stats(timestamps),
            "longest_silence_ms": max(b - a for a, b in pairwise([start, *timestamps, end])) / NS_PER_MS,
            "status_counts": dict(statuses[side]),
        }

    return {
        "duration_s": duration_s,
        "request_rate_hz_per_gripper": rate_hz,
        "poll_interval_ms": poll_ms,
        "staggered_requests": stagger,
        "host_poll_intervals": _interval_stats(polls),
        "grippers": grippers,
    }


def _print_summary(report: dict) -> None:
    def format_ms(value: float | None) -> str:
        return f"{value:.2f}" if value is not None else "n/a"

    host = report["host_poll_intervals"]
    print(f"Host poll intervals (ms)  p95 {format_ms(host['p95_ms'])}  max {format_ms(host['max_ms'])}")
    for side, stats in report["grippers"].items():
        gaps = stats["reply_intervals"]
        ratio = stats["replies_per_queued_request"]
        print(
            f"{side} (ID {stats['motor_id']})  queued {stats['requests_queued']}  "
            f"SDK rejected {stats['requests_rejected_by_sdk']}  missed slots {stats['request_slots_missed']}  "
            f"replies {stats['replies']} ({stats['reply_rate_hz']:.1f} Hz)"
        )
        print(
            f"  Reply intervals (ms)  p50 {format_ms(gaps['p50_ms'])}  p95 {format_ms(gaps['p95_ms'])}  "
            f"p99 {format_ms(gaps['p99_ms'])}  max {format_ms(gaps['max_ms'])}"
        )
        print(
            f"  Gaps >100 ms: {gaps['gaps_over_100_ms']}  >250 ms: {gaps['gaps_over_250_ms']}  "
            f"longest silence {stats['longest_silence_ms']:.2f} ms  "
            f"replies/queued {ratio if ratio is None else round(ratio, 3)}  status counts {stats['status_counts']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Reply intervals use consecutive valid replies observed by the workstation. "
            "The reply-to-request ratio compares counts because DM4310 status replies have no request ID. "
            "Close other Marvin SDK clients before running."
        ),
    )
    parser.add_argument("--robot-ip", default="6.6.7.190")
    parser.add_argument("--side", choices=("left", "right", "both"), default="both")
    parser.add_argument("--left-id", type=int, default=1)
    parser.add_argument("--right-id", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=30.0, help="Measurement window (default 30)")
    parser.add_argument(
        "--rate-hz", type=float, default=50.0, help="Status requests per second per gripper (default 50)"
    )
    parser.add_argument(
        "--poll-ms", type=float, default=1.0, help="Maximum requested sleep between SDK polls (default 1)"
    )
    parser.add_argument(
        "--stagger", action="store_true", help="Offset the right gripper by half a request period"
    )
    parser.add_argument("--json-output", type=Path, help="Write statistics to a new JSON file")
    args = parser.parse_args()

    for name, value in (
        ("--seconds", args.seconds),
        ("--rate-hz", args.rate_hz),
        ("--poll-ms", args.poll_ms),
    ):
        if not isfinite(value) or value <= 0:
            parser.error(f"{name} must be positive and finite")
    if args.rate_hz > 1000:
        parser.error("--rate-hz must be at most 1000 (the SDK processes sends every millisecond)")
    if args.seconds < 1e-9 or args.poll_ms < 1e-6:
        parser.error("--seconds and --poll-ms must represent at least one nanosecond")

    motor_ids: dict[Side, int] = {}
    if args.side in ("left", "both"):
        motor_ids["left"] = args.left_id
    if args.side in ("right", "both"):
        motor_ids["right"] = args.right_id
    if any(not 1 <= motor_id <= 15 for motor_id in motor_ids.values()):
        parser.error("DM4310 motor IDs must be between 1 and 15")

    print(
        f"Requesting status at {args.rate_hz:g} Hz per gripper for {args.seconds:g} s "
        f"({', '.join(motor_ids)}) from {args.robot_ip}",
        flush=True,
    )
    try:
        with open_dm4310_reader(args.robot_ip, motor_ids) as reader:
            report = _measure(
                reader,
                motor_ids,
                duration_s=args.seconds,
                rate_hz=args.rate_hz,
                poll_ms=args.poll_ms,
                stagger=args.stagger and len(motor_ids) == 2,
            )
        report["robot_ip"] = args.robot_ip
        _print_summary(report)
        if args.json_output is not None:
            with args.json_output.open("x") as output:
                json.dump(report, output, indent=2)
                output.write("\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Tianji gripper benchmark failed: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130)
    if any(stats["replies"] == 0 for stats in report["grippers"].values()):
        parser.exit(1, "At least one selected gripper returned no valid reply.\n")


if __name__ == "__main__":
    main()

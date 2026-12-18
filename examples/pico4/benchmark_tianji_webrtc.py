# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.11"
# dependencies = ["aiortc>=1.17.2,<2", "pillow>=10", "websockets>=15,<17"]
# ///
"""Benchmark decoded video from a Tianji Apex WebRTC room and save mosaic PNGs.

Run with Apex Camera active:
    uv run examples/pico4/benchmark_tianji_webrtc.py --duration 60

The JSON report and frame CSV measure workstation delivery of the mosaic.
Inspect the PNGs for missing, black, or stale camera tiles. Choose a free room
with --room if the headset or Apex viewer is already connected.
"""

import argparse
import asyncio
import csv
import json
import math
import statistics
from contextlib import suppress
from dataclasses import astuple, dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from aiortc.sdp import candidate_from_sdp
from av import VideoFrame
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

# Message IDs used by the Apex WebRTC viewer on the camera signaling port.
LOGIN, SEND_SIGNAL, SUBSCRIBE = 212, 215, 217
SDP, ICE = 0, 1


@dataclass
class FrameTiming:
    seconds: float
    media_seconds: float | None
    width: int
    height: int


async def signal(ws: ClientConnection, peer: RTCPeerConnection, room: str) -> None:
    await ws.send(json.dumps({"message_id": LOGIN, "peer_name": f"lerobot_benchmark_{uuid4().hex}"}))
    pending_candidates = []
    async for raw in ws:
        message = json.loads(raw)
        match message["message_id"]:
            case 318:
                if message["code"] != 0:
                    raise RuntimeError(f"Apex login failed: {message.get('reason') or message['code']}")
                await ws.send(json.dumps({"message_id": SUBSCRIBE, "type": 0, "channel_id": room}))
            case 321:
                if message["code"] not in (0, 1):
                    raise RuntimeError(
                        f"Apex room {room} unavailable: {message.get('reason') or message['code']}"
                    )
            case 319:
                body = message["body"]
                if message["type"] == SDP:
                    await peer.setRemoteDescription(RTCSessionDescription(sdp=body, type="offer"))
                    for candidate in pending_candidates:
                        await peer.addIceCandidate(candidate)
                    pending_candidates.clear()
                    await peer.setLocalDescription(await peer.createAnswer())
                    await ws.send(
                        json.dumps(
                            {
                                "message_id": SEND_SIGNAL,
                                "type": SDP,
                                "body": peer.localDescription.sdp,
                                "stream_id": message["stream_id"],
                            }
                        )
                    )
                elif message["type"] == ICE and body.get("candidate"):
                    candidate = candidate_from_sdp(body["candidate"].removeprefix("candidate:"))
                    candidate.sdpMid = body.get("mid")
                    candidate.sdpMLineIndex = body.get("mLineIndex")
                    if peer.remoteDescription is None:
                        pending_candidates.append(candidate)
                    else:
                        await peer.addIceCandidate(candidate)
            case 322:
                raise RuntimeError(f"Apex publisher disconnected from room {room}")
    raise RuntimeError("Apex closed the signaling connection")


async def capture(
    args: argparse.Namespace,
    frames: list[FrameTiming],
    samples: dict[int, tuple[int, VideoFrame]],
    report: dict,
) -> None:
    loop = asyncio.get_running_loop()
    opened = loop.time()
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    video = loop.create_future()

    @peer.on("track")
    def on_track(track: MediaStreamTrack) -> None:
        if track.kind == "video" and not video.done():
            video.set_result(track)

    async def receive() -> None:
        async with asyncio.timeout_at(opened + args.startup_timeout):
            track = await video
            frame = await track.recv()
        start = loop.time()
        report["first_frame_s"] = start - opened
        print(
            f"First decoded frame after {report['first_frame_s']:.2f}s. Measuring for {args.duration:g}s.",
            flush=True,
        )
        end = start + args.duration
        # A fixed monotonic deadline counts stalls even when the feed stops producing frames.
        with suppress(TimeoutError):
            async with asyncio.timeout_at(end):
                while True:
                    elapsed = loop.time() - start
                    if elapsed >= args.duration:
                        break
                    frames.append(FrameTiming(elapsed, frame.time, frame.width, frame.height))
                    if args.samples:
                        bucket = int(elapsed * args.samples / args.duration)
                        samples.setdefault(bucket, (len(frames), frame))
                    frame = await track.recv()
        report["window_completed"] = True

    try:
        async with connect(args.url, open_timeout=args.startup_timeout, proxy=None) as ws:
            signaling = asyncio.create_task(signal(ws, peer, args.room))
            recording = asyncio.create_task(receive())
            try:
                done, _ = await asyncio.wait((signaling, recording), return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                for task in (signaling, recording):
                    task.cancel()
                await asyncio.gather(signaling, recording, return_exceptions=True)
    except TimeoutError as error:
        raise RuntimeError(
            f"No decoded video within {args.startup_timeout:g}s (ICE {peer.iceConnectionState}). "
            "Check Apex Camera, the room, and the camera capture logs."
        ) from error
    finally:
        report["ice_state"] = peer.iceConnectionState
        stats = await peer.getStats()
        report["inbound_video_rtp"] = [
            {
                "ssrc": stat.ssrc,
                "packets_received": stat.packetsReceived,
                "packets_lost": stat.packetsLost,
                "jitter_ms": stat.jitter * 1000,
            }
            for stat in stats.values()
            if stat.type == "inbound-rtp" and stat.kind == "video"
        ]
        await peer.close()


def summarize(args: argparse.Namespace, frames: list[FrameTiming], report: dict) -> None:
    gaps = [(right.seconds - left.seconds) * 1000 for left, right in pairwise(frames)]
    max_silence = args.duration * 1000
    if frames:
        max_silence = max(
            max(gaps, default=0),
            frames[0].seconds * 1000,
            (args.duration - frames[-1].seconds) * 1000,
        )
    fps = len(frames) / args.duration
    p99 = sorted(gaps)[math.ceil(0.99 * len(gaps)) - 1] if gaps else None
    report.update(
        decoded_frames=len(frames),
        decoded_fps=fps if report.get("window_completed") else None,
        resolutions=sorted({f"{f.width}x{f.height}" for f in frames}),
        median_frame_gap_ms=statistics.median(gaps) if gaps else None,
        p99_frame_gap_ms=p99,
        max_silence_ms=max_silence if report.get("window_completed") else None,
        repeated_media_timestamps=sum(
            left.media_seconds is not None and left.media_seconds == right.media_seconds
            for left, right in pairwise(frames)
        ),
        timing_pass=bool(
            report.get("window_completed")
            and "error" not in report
            and fps >= args.min_fps
            and max_silence <= args.max_gap_ms
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="ws://6.6.7.100:8554", help="Apex WebSocket signaling URL")
    parser.add_argument("--room", default="10", help="Apex camera room")
    parser.add_argument("--duration", type=float, default=60, help="Measurement duration in seconds")
    parser.add_argument("--startup-timeout", type=float, default=30, help="Seconds to wait for decoded video")
    parser.add_argument("--samples", type=int, default=5, help="Maximum PNG samples spaced through the run")
    parser.add_argument("--min-fps", type=float, default=28.5, help="Minimum average decoded FPS")
    parser.add_argument("--max-gap-ms", type=float, default=150, help="Maximum allowed time without a frame")
    parser.add_argument("--output", type=Path, help="New directory for the JSON, CSV and PNGs")
    args = parser.parse_args()
    limits = (args.duration, args.startup_timeout, args.min_fps, args.max_gap_ms)
    if not all(math.isfinite(limit) and limit > 0 for limit in limits) or args.samples < 0:
        parser.error("duration and timing limits must be positive and finite, and samples cannot be negative")

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or Path("outputs") / "tianji_webrtc" / run_id
    try:
        output.mkdir(parents=True)
    except OSError as error:
        parser.error(str(error))

    print(f"Receiving Apex room {args.room} at {args.url}. Output directory {output.resolve()}", flush=True)
    report = {
        "room": args.room,
        "duration_s": args.duration,
        "min_fps": args.min_fps,
        "max_allowed_gap_ms": args.max_gap_ms,
        "sample_files": [],
    }
    frames: list[FrameTiming] = []
    samples: dict[int, tuple[int, VideoFrame]] = {}
    try:
        asyncio.run(capture(args, frames, samples, report))
    except MediaStreamError:
        report["error"] = "The remote video track ended before the benchmark finished."
    except (OSError, RuntimeError, ValueError, KeyError, WebSocketException) as error:
        report["error"] = f"{type(error).__name__}: {error}"
    except KeyboardInterrupt:
        report["error"] = "Interrupted"

    with (output / "frames.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "receive_seconds", "media_seconds", "width", "height"])
        writer.writerows((index, *astuple(frame)) for index, frame in enumerate(frames, 1))
    for index, frame in samples.values():
        filename = f"frame_{index:06d}.png"
        frame.to_image().save(output / filename)
        report["sample_files"].append(filename)
    summarize(args, frames, report)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if report.get("window_completed"):
        print(
            f"{report['decoded_fps']:.2f} FPS, longest silence {report['max_silence_ms']:.1f} ms "
            f"(targets: >= {args.min_fps:g} FPS and <= {args.max_gap_ms:g} ms)"
        )
    if "error" in report:
        print(report["error"])
    print(f"Timing {'PASS' if report['timing_pass'] else 'FAIL'}. Saved {len(samples)} mosaic PNGs.")
    return 0 if report["timing_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

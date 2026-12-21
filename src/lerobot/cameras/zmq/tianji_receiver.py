# SPDX-License-Identifier: Apache-2.0
"""Receive and decode complete Tianji camera sets on a background thread."""

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from lerobot.utils.import_utils import _zmq_available, require_package

from .protocol import CAMERA_ROLES, SET_TOPIC, FrameSet, unpack_frame_set

if TYPE_CHECKING or _zmq_available:
    import zmq

logger = logging.getLogger(__name__)
QUEUE_DEPTH = 6


@dataclass
class TianjiCameraSetConfig:
    server_address: str = "6.6.7.100"
    port: int = 5556
    width: int = 640
    height: int = 496
    ids: tuple[int, int, int] = (0, 4, 5)
    timeout_ms: int = 5000
    max_age_ms: int = 150

    def __post_init__(self) -> None:
        if not self.server_address or not 1 <= self.port <= 65535:
            raise ValueError("Tianji camera stream needs a host and valid port")
        if min(self.width, self.height, self.timeout_ms, self.max_age_ms) <= 0:
            raise ValueError("Tianji camera dimensions and timeouts must be positive")
        if len(set(self.ids)) != 3 or any(not 0 <= csi <= 255 for csi in self.ids):
            raise ValueError("Tianji camera ids must be three distinct CSI IDs in head, left, right order")

    @property
    def image_features(self) -> dict[str, tuple[int, int, int]]:
        return dict.fromkeys(CAMERA_ROLES, (self.height, self.width, 3))


_TIMING_FIELDS = [
    "set_sequence",
    "publish_unix_ns",
    "publish_pipeline_ns",
    "receive_unix_ns",
    "state_read_unix_ns",
    "action_send_unix_ns",
    *(f"{role}_sequence" for role in CAMERA_ROLES),
    *(f"{role}_pipeline_ns" for role in CAMERA_ROLES),
]
CAMERA_SET_FEATURES = {
    "tianji.camera_session": {"dtype": "string", "shape": (1,), "names": None},
    "tianji.camera_timing": {"dtype": "int64", "shape": (len(_TIMING_FIELDS),), "names": _TIMING_FIELDS},
}


@dataclass(frozen=True)
class CameraSet:
    batch: FrameSet
    images: dict[str, NDArray[np.uint8]]
    received_ns: int
    received_unix_ns: int

    def recording_frame(self, state_ns: int, action_ns: int) -> dict:
        batch = self.batch
        return {
            "tianji.camera_session": batch.session.hex(),
            "tianji.camera_timing": np.array(
                [
                    batch.sequence,
                    batch.publish_ns,
                    batch.running_ns,
                    self.received_unix_ns,
                    state_ns,
                    action_ns,
                    *(f.sequence for f in batch.frames),
                    *(f.pts_ns for f in batch.frames),
                ],
                dtype=np.int64,
            ),
        }


class TianjiCameraReceiver:
    """One socket and decoder for all views, with both latest and ordered reads."""

    def __init__(self, config: TianjiCameraSetConfig):
        self.config = config
        self._changed = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._failure: Exception | None = None
        self._latest: CameraSet | None = None
        self._last_valid_ns: int | None = None
        self._queue: deque[CameraSet] = deque(maxlen=QUEUE_DEPTH)

    @property
    def endpoint(self) -> str:
        return f"tcp://{self.config.server_address}:{self.config.port}"

    def connect(self) -> None:
        require_package("pyzmq", extra="pyzmq-dep", import_name="zmq")
        if self._thread is not None:
            raise RuntimeError("Tianji camera receiver is already running")
        self._stop.clear()
        self._failure = None
        self._thread = threading.Thread(target=self._receive, name="tianji-camera", daemon=True)
        self._thread.start()
        try:
            with self._changed:
                ready = self._changed.wait_for(
                    lambda: self._latest is not None or self._failure is not None,
                    self.config.timeout_ms / 1000,
                )
                if not ready:
                    raise TimeoutError(f"No valid Tianji camera set from {self.endpoint}")
                self._fresh_latest()
        except BaseException:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        with self._changed:
            self._latest = None
            self._last_valid_ns = None
            self._queue.clear()

    def _fresh_latest(self) -> CameraSet:
        if self._failure is not None:
            raise ConnectionError(f"Tianji camera receiver failed at {self.endpoint}") from self._failure
        # if self._latest is None or self._is_stale(self._latest):
        #     raise TimeoutError(f"Tianji camera set unavailable or stale at {self.endpoint}")
        return self._latest

    def _is_stale(self, item: CameraSet) -> bool:
        return time.monotonic_ns() - item.received_ns > self.config.max_age_ms * 1_000_000

    def latest(self) -> CameraSet:
        with self._changed:
            return self._fresh_latest()

    def clear_queue(self) -> None:
        with self._changed:
            self._queue.clear()

    def next_set(self) -> CameraSet | None:
        with self._changed:
            # Allow an in-progress decode to establish the new session.
            if (
                self._latest is None
                and self._last_valid_ns is not None
                and self._failure is None
                and time.monotonic_ns() - self._last_valid_ns <= self.config.max_age_ms * 1_000_000
            ):
                return None
            self._fresh_latest()
            while self._queue:
                item = self._queue.popleft()
                if not self._is_stale(item):
                    return item
            return None

    def _decode(self, batch: FrameSet) -> dict[str, NDArray[np.uint8]]:
        if tuple(f.csi_id for f in batch.frames) != tuple(self.config.ids):
            raise ValueError("unexpected CSI IDs")
        images = {}
        for frame in batch.frames:
            if (frame.width, frame.height) != (self.config.width, self.config.height):
                raise ValueError(f"unexpected dimensions for {frame.role}")
            bgr = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape != (frame.height, frame.width, 3):
                raise ValueError(f"invalid JPEG for {frame.role}")
            # The Tianji head and wrist cameras are mounted upside down.
            upright_bgr = cv2.rotate(bgr, cv2.ROTATE_180)
            images[frame.role] = cv2.cvtColor(upright_bgr, cv2.COLOR_BGR2RGB)
        return images

    def _receive(self) -> None:
        session = None
        sequence = -1
        frame_sequences: tuple[int, ...] = ()
        consecutive_errors = 0
        try:
            with zmq.Context() as context, context.socket(zmq.SUB) as sub:
                sub.setsockopt(zmq.LINGER, 0)
                sub.setsockopt(zmq.RCVHWM, QUEUE_DEPTH)
                sub.setsockopt(zmq.SUBSCRIBE, SET_TOPIC)
                sub.connect(self.endpoint)
                while not self._stop.is_set():
                    if not sub.poll(50):
                        continue
                    data = sub.recv()
                    received_ns, received_unix_ns = time.monotonic_ns(), time.time_ns()
                    try:
                        batch = unpack_frame_set(data)
                        if batch.session != session:
                            session, sequence = batch.session, -1
                            frame_sequences = ()
                            with self._changed:
                                self._latest = None
                                self._queue.clear()
                        if batch.sequence <= sequence:
                            continue
                        sequence = batch.sequence
                        current_sequences = tuple(f.sequence for f in batch.frames)
                        if frame_sequences and any(
                            current <= previous
                            for previous, current in zip(frame_sequences, current_sequences, strict=True)
                        ):
                            raise ValueError("source frame sequence failed to advance")
                        images = self._decode(batch)
                    except (ValueError, cv2.error) as error:
                        consecutive_errors += 1
                        if consecutive_errors == 1:
                            logger.warning("Rejected Tianji camera set from %s: %s", self.endpoint, error)
                        continue
                    consecutive_errors = 0
                    frame_sequences = current_sequences
                    item = CameraSet(batch, images, received_ns, received_unix_ns)
                    with self._changed:
                        self._latest = item
                        self._last_valid_ns = received_ns
                        self._queue.append(item)
                        self._changed.notify_all()
        except Exception as error:
            with self._changed:
                self._failure = error
                self._latest = None
                self._queue.clear()
                self._changed.notify_all()

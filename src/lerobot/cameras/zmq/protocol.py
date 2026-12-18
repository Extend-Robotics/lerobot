"""Single-part camera transport: NUL-terminated topic, versioned header, JPEG data.

Every frame is one ZMQ message so SUB filtering precedes CONFLATE. Server and
client must both use this protocol; the previous JSON protocol is unsupported.
The timestamp is server wall time, not a clock-synchronized freshness guarantee.
"""

import struct
from typing import NamedTuple

_HEADER = struct.Struct("!4s16sQd")
_MAGIC = b"LZQ1"


def camera_topic(name: str) -> bytes:
    """Include a delimiter so camera names cannot match longer name prefixes."""
    if not name or "\0" in name:
        raise ValueError("Camera name must be nonempty and contain no NUL characters")
    return name.encode("utf-8") + b"\0"


def pack_frame(name: str, session: bytes, sequence: int, timestamp: float, jpeg: bytes) -> bytes:
    """Serialize one frame, including a session ID that changes on server restart."""
    if len(session) != 16:
        raise ValueError("Session ID must contain 16 bytes")
    return camera_topic(name) + _HEADER.pack(_MAGIC, session, sequence, timestamp) + jpeg


def unpack_frame(message: bytes, name: str) -> tuple[bytes, int, float, bytes]:
    """Validate the topic/version and return session, sequence, time, and JPEG."""
    topic = camera_topic(name)
    if not message.startswith(topic):
        raise ValueError("Unexpected camera topic")
    offset = len(topic)
    if len(message) <= offset + _HEADER.size:
        raise ValueError("Truncated camera frame")
    magic, session, sequence, timestamp = _HEADER.unpack_from(message, offset)
    if magic != _MAGIC:
        raise ValueError("Unsupported camera protocol version")
    return session, sequence, timestamp, message[offset + _HEADER.size :]


# Separate topic and magic keep existing LZQ1 subscribers unchanged. All integers
# are unsigned, network byte order. The three descriptors precede all JPEG data.
SET_TOPIC = camera_topic("tianji")
CAMERA_ROLES = ("head_camera", "left_wrist_camera", "right_wrist_camera")
_SET_HEADER = struct.Struct("!4s16sQQQ")  # magic, session, sequence, Unix ns, pipeline running ns
_SET_MAGIC = b"LZS1"
_DESCRIPTOR = struct.Struct("!BBQQHHI")  # role index, CSI, sequence, running ns, width, height, bytes


class CameraFrame(NamedTuple):
    role: str
    csi_id: int
    sequence: int
    pts_ns: int
    width: int
    height: int
    jpeg: bytes


class FrameSet(NamedTuple):
    session: bytes
    sequence: int
    publish_ns: int
    running_ns: int
    frames: tuple[CameraFrame, ...]


def valid_jpeg_envelope(jpeg: bytes) -> bool:
    """Reject missing JPEG boundaries. Decoders must still verify the image."""
    return len(jpeg) > 4 and jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")


def _validate_set(batch: FrameSet) -> None:
    if len(batch.session) != 16:
        raise ValueError("Session ID must contain 16 bytes")
    if tuple(f.role for f in batch.frames) != CAMERA_ROLES or len({f.csi_id for f in batch.frames}) != 3:
        raise ValueError("Expected head, left wrist and right wrist from distinct CSI inputs")
    for frame in batch.frames:
        if not frame.width or not frame.height or not valid_jpeg_envelope(frame.jpeg):
            raise ValueError(f"Invalid dimensions or JPEG for {frame.role}")


def pack_frame_set(batch: FrameSet) -> bytes:
    """Pack a complete three-camera set as one ZeroMQ message."""
    _validate_set(batch)
    header = _SET_HEADER.pack(_SET_MAGIC, batch.session, batch.sequence, batch.publish_ns, batch.running_ns)
    descriptors = (
        _DESCRIPTOR.pack(i, f.csi_id, f.sequence, f.pts_ns, f.width, f.height, len(f.jpeg))
        for i, f in enumerate(batch.frames)
    )
    return b"".join((SET_TOPIC, header, *descriptors, *(f.jpeg for f in batch.frames)))


def unpack_frame_set(message: bytes) -> FrameSet:
    """Validate framing and identities without decoding the payloads."""
    offset = len(SET_TOPIC)
    payload = offset + _SET_HEADER.size + len(CAMERA_ROLES) * _DESCRIPTOR.size
    if not message.startswith(SET_TOPIC) or len(message) < payload:
        raise ValueError("Unexpected topic or truncated camera set")
    magic, session, sequence, publish_ns, running_ns = _SET_HEADER.unpack_from(message, offset)
    if magic != _SET_MAGIC:
        raise ValueError("Unsupported camera set version")
    offset += _SET_HEADER.size
    frames = []
    for i, role in enumerate(CAMERA_ROLES):
        index, csi, seq, pts, width, height, size = _DESCRIPTOR.unpack_from(message, offset)
        if index != i or payload + size > len(message):
            raise ValueError("Unexpected camera role or truncated JPEG")
        frames.append(CameraFrame(role, csi, seq, pts, width, height, message[payload : payload + size]))
        offset += _DESCRIPTOR.size
        payload += size
    if payload != len(message):
        raise ValueError("Trailing data in camera set")
    batch = FrameSet(session, sequence, publish_ns, running_ns, tuple(frames))
    _validate_set(batch)
    return batch

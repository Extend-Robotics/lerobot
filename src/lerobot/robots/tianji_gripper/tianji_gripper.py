"""One parallel-jaw gripper over the Marvin Pro Apex Tool ROS 2 interface."""

from math import isfinite
from threading import Condition, Lock, Thread
from time import monotonic
from typing import TYPE_CHECKING

from lerobot.lerobot_types import RobotAction, RobotObservation

from ..robot import Robot
from .config_tianji_gripper import TianjiGripperConfig

if TYPE_CHECKING:
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.publisher import Publisher
    from std_msgs.msg import Float32MultiArray

POSITION = "gripper.pos"
FEEDBACK_FIELDS = (POSITION, "gripper.vel", "gripper.effort")


class TianjiGripper(Robot):
    """Apex-native position, velocity and effort feedback with normalized position commands.

    Feedback units are supplied by the configured DM or ZY driver. The position
    command is a separate 0–1 target whose opening direction depends on calibration.
    """

    config_class = TianjiGripperConfig
    name = "tianji_gripper"

    def __init__(self, config: TianjiGripperConfig):
        self.config = config
        self._connected = False
        self._context: Context | None = None
        self._node: Node | None = None
        self._executor: SingleThreadedExecutor | None = None
        self._thread: Thread | None = None
        self._publisher: Publisher | None = None
        self._lifecycle = Lock()
        self._feedback = Condition()
        self._observation: dict[str, float] | None = None
        self._received_at = 0.0
        suffix = "L" if config.side == "left" else "R"
        self._feedback_topic = f"{config.ros_namespace}/info/gripper_feedback_{suffix}"
        self._command_topic = f"{config.ros_namespace}/control/gripperValue{suffix}"
        super().__init__(config)

    @property
    def action_features(self) -> dict[str, type]:
        return {POSITION: float}

    @property
    def observation_features(self) -> dict[str, type]:
        return dict.fromkeys(FEEDBACK_FIELDS, float)

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True  # Apex Tool owns the gripper calibration.

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:
        with self._lifecycle:
            self._connect()

    def _connect(self) -> None:
        if self._context is not None:
            raise ConnectionError("Tianji gripper is already connected")
        try:
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from rclpy.qos import QoSProfile, ReliabilityPolicy
            from std_msgs.msg import Float32, Float32MultiArray
        except ImportError as exc:
            raise ImportError(
                "Tianji grippers require ROS 2 rclpy and std_msgs for your Python interpreter. "
                "Source the ROS 2 environment and use the same DDS domain as Apex Tool."
            ) from exc

        try:
            self._context = Context()
            self._context.init()
            self._node = Node(
                f"lerobot_tianji_gripper_{self.config.side}",
                context=self._context,
                use_global_arguments=False,
            )
            self._node.create_subscription(
                Float32MultiArray,
                self._feedback_topic,
                self._on_feedback,
                QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
            )
            if not self.config.read_only:
                self._publisher = self._node.create_publisher(Float32, self._command_topic, 1)
            self._executor = SingleThreadedExecutor(context=self._context)
            self._executor.add_node(self._node)
            thread = Thread(
                target=self._executor.spin, name=f"tianji-gripper-{self.config.side}", daemon=True
            )
            thread.start()
            self._thread = thread
            with self._feedback:
                if not self._feedback.wait_for(self._has_fresh_feedback, self.config.connect_timeout_s):
                    raise TimeoutError(
                        f"No valid feedback on {self._feedback_topic}. Check Apex Tool and DDS."
                    )
                self._connected = True
        except BaseException:
            self._disconnect()
            raise

    def _on_feedback(self, message: "Float32MultiArray") -> None:
        # DM reports position, velocity and torque first. ZY uses position, speed and force.
        values = tuple(message.data[: len(FEEDBACK_FIELDS)])
        if len(values) != len(FEEDBACK_FIELDS) or not all(map(isfinite, values)):
            return
        with self._feedback:
            self._observation = dict(zip(FEEDBACK_FIELDS, values, strict=True))
            self._received_at = monotonic()
            self._feedback.notify_all()

    def _has_fresh_feedback(self) -> bool:
        return (
            self._observation is not None and monotonic() - self._received_at <= self.config.state_timeout_s
        )

    def get_observation(self) -> RobotObservation:
        with self._feedback:
            if not self._connected:
                raise ConnectionError("Tianji gripper is disconnected")
            if self._observation is None or not self._has_fresh_feedback():
                raise TimeoutError(f"Gripper feedback is stale on {self._feedback_topic}")
            return self._observation.copy()

    def prepare_action(self, action: RobotAction) -> RobotAction:
        if self.config.read_only:
            raise PermissionError("Tianji gripper commands are disabled in read-only mode")
        if set(action) != {POSITION}:
            raise ValueError(f"Expected exactly one target named {POSITION}")
        position = float(action[POSITION])
        if not isfinite(position) or not 0.0 <= position <= 1.0:
            raise ValueError("Tianji gripper target must be between 0 and 1")
        self.get_observation()
        return {POSITION: position}

    def send_action(self, action: RobotAction) -> RobotAction:
        with self._feedback:
            sent = self.prepare_action(action)
            if not self._connected or self._publisher is None:
                raise ConnectionError("Tianji gripper is disconnected")
            if self._publisher.get_subscription_count() == 0:
                raise ConnectionError(f"No Apex Tool command subscriber on {self._command_topic}")
            from std_msgs.msg import Float32

            self._publisher.publish(Float32(data=sent[POSITION]))
        return sent

    def disconnect(self) -> None:
        with self._lifecycle:
            self._disconnect()

    def _disconnect(self) -> None:
        with self._feedback:
            self._connected = False
            self._publisher = None
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        if self._context is not None:
            self._context.try_shutdown()
            self._context = None
        with self._feedback:
            self._observation = None

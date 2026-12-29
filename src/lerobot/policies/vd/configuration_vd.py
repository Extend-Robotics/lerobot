from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig


@PreTrainedConfig.register_subclass("vd")
@dataclass
class VDConfig(PreTrainedConfig):
    """A DINOv3 encoder with one MolmoAct2 action block per vision layer."""

    # Use all visual features by default. Keep image_key for single-camera checkpoints.
    image_keys: list[str] | None = None
    image_key: str | None = None
    n_obs_steps: int = 1
    max_state_dim: int = 32
    use_state: bool = False
    # Relative targets use the raw state at the start of each chunk, independently of use_state.
    use_relative_actions: bool = False
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    action_feature_names: list[str] | None = None  # Filled from dataset metadata by make_policy.
    chunk_size: int = 16
    n_action_steps: int = 8
    num_inference_steps: int = 10

    # DINOv3 supplies the vision dimensions, preprocessing and action expert depth.
    encoder_name_or_path: str = "facebook/dinov3-vitl16-pretrain-lvd1689m"

    # Action expert only. Its cross-attention projects DINOv3 keys and values to this width.
    hidden_size: int = 192
    num_heads: int = 6

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,  # DINOv3 applies its own ImageNet normalization.
            "ACTION": NormalizationMode.MIN_MAX,
            "STATE": NormalizationMode.MIN_MAX,
        }
    )

    # Training preset.
    compile_model: bool = False
    compile_mode: str = "default"
    optimizer_lr: float = 1e-4
    optimizer_weight_decay: float = 1e-4
    scheduler_warmup_steps: int = 500
    scheduler_decay_steps: int = 40_000

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.encoder_name_or_path or not self.encoder_name_or_path.strip():
            raise ValueError("encoder_name_or_path must identify a pretrained DINOv3 ViT.")
        if self.n_obs_steps != 1:
            raise ValueError("VDPolicy requires n_obs_steps=1.")
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError("n_action_steps must be between 1 and chunk_size.")
        if self.num_inference_steps < 1:
            raise ValueError("num_inference_steps must be positive.")
        if self.num_heads < 1 or self.hidden_size < 1 or self.hidden_size % (2 * self.num_heads):
            raise ValueError("The action expert requires a positive, even hidden_size per attention head.")

    @property
    def resolved_image_keys(self) -> list[str]:
        """Resolve the camera order after the factory has populated input_features."""
        if self.image_key is not None:
            if self.image_keys is not None:
                raise ValueError("Specify only one of image_key and image_keys.")
            return [self.image_key]
        return self.image_keys if self.image_keys is not None else list(self.image_features)

    @property
    def action_dim(self) -> int:
        action = self.action_feature
        if action is None or len(action.shape) != 1:
            raise ValueError("VDPolicy requires a vector action feature.")
        return action.shape[0]

    def validate_features(self) -> None:
        keys = self.resolved_image_keys
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("VDPolicy requires a nonempty list of distinct RGB image_keys.")
        images = self.image_features
        for key in keys:
            image = images.get(key)
            if image is None or len(image.shape) != 3 or image.shape[0] != 3:
                raise ValueError(f"Expected an RGB image feature with shape (3, H, W) at {key!r}.")
        if self.action_dim < 1:
            raise ValueError("VDPolicy requires a nonempty vector action feature.")
        if self.use_relative_actions:
            state = self.robot_state_feature
            if state is None or len(state.shape) != 1 or state.shape[0] < self.action_dim:
                raise ValueError(
                    "VD relative actions require observation.state covering all action dimensions."
                )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(lr=self.optimizer_lr, weight_decay=self.optimizer_weight_decay)

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        return CosineDecayWithWarmupSchedulerConfig(
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
            peak_lr=self.optimizer_lr,
            decay_lr=0.05 * self.optimizer_lr,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None

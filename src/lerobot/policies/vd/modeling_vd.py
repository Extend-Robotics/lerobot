"""VDPolicy adapted from pusht_rl.vision_policy_v2 for LeRobot RGB observations.

Tensor axes used below:
    B = batch, T = chunk length, K = executed steps, A = action dimensions.
    M = cameras, H, W = processed image height and width, P = patches per camera.
    N = 1 class token + register tokens + P patches (201 tokens for ViT-L/16).
    V = vision width = heads * D, D = channels per vision attention head.
    E, F = expert heads and channels per head, with E * F = action expert width.
"""

from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import torch
from einops import rearrange, reduce
from torch import Tensor, nn
import torch.nn.functional as F  # noqa: N812

from lerobot.optim.optimizers import OptimizerParams
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.import_utils import _transformers_available, require_package

from .configuration_vd import VDConfig

if TYPE_CHECKING or _transformers_available:
    from transformers.models.dinov3_vit import DINOv3ViTConfig, DINOv3ViTModel
    from transformers.models.dinov3_vit.modeling_dinov3_vit import (
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    from lerobot.policies.molmoact2.molmoact2_hf_model.configuration_molmoact2 import (
        MolmoAct2ActionExpertConfig,
    )
    from lerobot.policies.molmoact2.molmoact2_hf_model.modeling_molmoact2 import (
        ActionExpert,
        ActionExpertContext,
    )


class VDPolicy(PreTrainedPolicy):
    """LeRobot interface for flow matching and chunked execution."""

    config_class = VDConfig
    name = "vd"

    def __init__(
        self,
        config: VDConfig,
        *,
        _checkpoint: str | Path | None = None,
        _hub_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        require_package("transformers", extra="vd")
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.image_keys = config.resolved_image_keys
        self.model = VDModel(config, checkpoint=_checkpoint or config.pretrained_path, hub_kwargs=_hub_kwargs)
        if config.compile_model:
            # Compile the training forward in place to preserve checkpoint keys and keep sampling eager.
            self.model.compile(mode=config.compile_mode)
        self.reset()

    def _save_pretrained(self, save_directory: Path) -> None:
        """Bundle the encoder metadata alongside the full policy weights for offline use."""
        from lerobot.distributed.utils import is_main_process

        super()._save_pretrained(save_directory)
        if is_main_process():
            self.model.model.config.save_pretrained(save_directory / "encoder")

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path: str | Path, **kwargs: Any) -> Self:
        """A complete VD checkpoint already contains the vision weights."""
        kwargs.setdefault("strict", True)
        hub_keys = ("revision", "token", "cache_dir", "local_files_only", "force_download")
        hub_kwargs = {key: kwargs[key] for key in hub_keys if key in kwargs}
        return super().from_pretrained(
            pretrained_name_or_path, _checkpoint=pretrained_name_or_path, _hub_kwargs=hub_kwargs, **kwargs
        )

    def get_optim_params(self) -> OptimizerParams:
        return (p for p in self.model.parameters() if p.requires_grad)

    def reset(self) -> None:
        """Discard queued actions at the start of an episode."""
        self._action_queue: deque[Tensor] = deque(maxlen=self.config.n_action_steps)  # K entries of [B, A]

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        """Serve the first n_action_steps from each predicted chunk, one action per call."""
        if not self._action_queue:
            chunk = self.predict_action_chunk(batch, noise=noise)  # [B, T, A]
            actions = chunk[:, : self.config.n_action_steps]  # [B, K, A]
            time_first = rearrange(actions, "b k a -> k b a")  # [K, B, A]
            self._action_queue.extend(time_first)  # K entries of [B, A]
        return self._action_queue.popleft()  # [B, A]

    def _images(self, batch: dict[str, Tensor]) -> Tensor:
        """Stack resized frames in the same camera order for training and inference."""
        frames = [batch[key] for key in self.image_keys]  # M frames of [B, 3, H, W]
        return torch.stack(frames, dim=1)  # [B, M, 3, H, W]

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        """Predict the full action chunk from the preprocessed camera frames."""
        self.eval()
        images = self._images(batch)  # [B, M, 3, H, W]

        state = None
        if self.config.use_state:
            state = batch[OBS_STATE]  #[B, S]

        return self.model.sample_actions(images, state=state, noise=noise)  # [B, T, A]

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, None]:
        """Average the flow-matching loss over actions inside the episode."""
        images = self._images(batch)  # [B, M, 3, H, W]
        actions = batch[ACTION]  # [B, T, A]

        state = None
        if self.config.use_state:
            state = batch[OBS_STATE]  #[B, S]
    
        action_is_pad = batch.get("action_is_pad")  # [B, T] or None
        if action_is_pad is not None:
            # PushT fills the tail with the lower action bound before interpolation.
            pad_mask = rearrange(action_is_pad, "b t -> b t 1")  # [B, T, 1]
            actions = actions.masked_fill(pad_mask, -1.0)  # [B, T, A]

        losses = self.model(images, actions, state=state)  # [B, T]
        if action_is_pad is None:
            loss = reduce(losses, "b t ->", "mean")  # scalar
            return loss, None

        valid = ~action_is_pad  # [B, T]
        num_valid = reduce(valid, "b t ->", "sum")  # scalar
        denominator = num_valid.clamp_min(1)  # scalar
        valid_losses = losses.masked_fill(action_is_pad, 0)  # [B, T]
        total_loss = reduce(valid_losses, "b t ->", "sum")  # scalar
        loss = total_loss / denominator  # scalar
        return loss, None


class VDModel(nn.Module):
    """Flow model conditioned on the keys and values from each DINOv3 layer."""

    def __init__(
        self,
        config: VDConfig,
        *,
        checkpoint: str | Path | None = None,
        hub_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.model = _build_vision_encoder(config.encoder_name_or_path, checkpoint, hub_kwargs)
        vision = self.model.config
        self.action_expert = ActionExpert(
            MolmoAct2ActionExpertConfig(
                num_layers=vision.num_hidden_layers,
                hidden_size=config.hidden_size,
                num_heads=config.num_heads,
                max_action_horizon=config.chunk_size,
                max_action_dim=config.action_dim,
            ),
            llm_dim=vision.hidden_size,
            llm_kv_dim=config.hidden_size,
            llm_num_layers=vision.num_hidden_layers,
        )
        self.cache_k_proj = nn.Linear(vision.hidden_size, config.hidden_size, bias=False)
        self.cache_v_proj = nn.Linear(vision.hidden_size, config.hidden_size, bias=False)

        if self.config.use_state:
            self.state_embed = nn.Sequential(
                nn.Linear(self.config.max_state_dim, config.hidden_size),
                nn.SiLU(),
                nn.Linear(config.hidden_size, config.hidden_size),
                )

            self.state_k_proj = nn.ModuleList(
                nn.Linear(config.hidden_size, config.hidden_size, bias=False)
                for _ in range(vision.num_hidden_layers)
            )
            self.state_v_proj = nn.ModuleList(
                nn.Linear(config.hidden_size, config.hidden_size, bias=False)
                for _ in range(vision.num_hidden_layers)
            )

        # Each view uses the same spatial positions. Tag its projected tokens with a camera identity.
        self.num_cameras = len(config.resolved_image_keys)
        self.camera_embeddings = None
        if self.num_cameras > 1:
            embeddings = torch.empty(1, self.num_cameras, 1, config.hidden_size)  # [1, M, 1, E * F]
            nn.init.normal_(embeddings, std=0.02)  # [1, M, 1, E * F]
            self.camera_embeddings = nn.Parameter(embeddings)  # [1, M, 1, E * F]

    def _merge_camera_tokens(self, tokens: Tensor, identity: Tensor) -> Tensor:
        """Concatenate projected tokens within each sample, preserving camera order."""
        views = rearrange(
            tokens, "(batch camera) token width -> batch camera token width", camera=self.num_cameras
        )  # [B * M, N, E * F] -> [B, M, N, E * F]
        tagged = views + identity  # [B, M, N, E * F], broadcast over batch and tokens
        return rearrange(
            tagged, "batch camera token width -> batch (camera token) width"
        )  # [B, M * N, E * F]

    def encode_views_and_state(self, pixels: Tensor, state_kv: Tensor | None = None) -> list[tuple[Tensor, Tensor]]:
        """Share the camera-tagged DINOv3 features between action experts."""
        if pixels.ndim == 4:
            pixels = rearrange(pixels, "batch rgb h w -> batch 1 rgb h w")  # [B, 3, H, W] -> [B, 1, 3, H, W]
        if pixels.shape[1] != self.num_cameras:
            raise ValueError(f"Expected {self.num_cameras} cameras, got {pixels.shape[1]}.")
        frames = rearrange(
            pixels, "batch camera channel height width -> (batch camera) channel height width"
        )  # [B, M, 3, H, W] -> [B * M, 3, H, W]
        cache = self._get_vision_cache(frames)  # per layer, two [B * M, N, E * F] tensors
        if self.camera_embeddings is not None:
            identity = self.camera_embeddings.to(cache[0][0].dtype)  # [1, M, 1, E * F]
        for index, (key, value) in enumerate(cache):
            if self.camera_embeddings is not None:
                key = self._merge_camera_tokens(key, identity)  # [B, M * N, E * F]
                value = self._merge_camera_tokens(value, identity)  # [B, M * N, E * F]
            if state_kv is not None:
                state_k, state_v = state_kv[index]  # each [B, 1, D]
                key = torch.cat((key,state_k), dim=1)
                value = torch.cat((value,state_v), dim=1)
            cache[index] = (key, value)  # two [B, M * N, E * F] tensors
        return cache  # per layer, two [B, M * N, E * F] tensors

    def encode(self, pixels: Tensor, state_kv: Tensor | None = None) -> "ActionExpertContext":
        """Encode all views independently in one DINOv3 batch, once for all flow steps."""
        cache = self.encode_views_and_state(pixels, state_kv)  # per layer, two [B, M * N, E * F] tensors
        return self.action_expert.prepare_context(
            encoder_kv_states=cache,
            batch_size=pixels.shape[0],
            seq_len=self.config.chunk_size,
            device=pixels.device,
            dtype=pixels.dtype,
        )  # per layer, projected keys and values [B, M * N, E, F]

    def velocity(self, x: Tensor, t: Tensor, cond: "ActionExpertContext") -> Tensor:
        """Predict velocity for noisy actions [B, T, A] at flow times [B]."""
        return self.action_expert.forward_with_context(x, t, context=cond)  # [B, T, A]

    def forward(self, images: Tensor, actions: Tensor, state: Tensor | None = None) -> Tensor:
        """Return the squared velocity error per action, shaped (batch, chunk_size)."""
        noise = torch.randn_like(actions)  # [B, T, A]
        time = torch.rand(actions.shape[0], device=actions.device, dtype=actions.dtype)  # [B]
        t = rearrange(time, "b -> b 1 1")  # [B, 1, 1]
        noise_weight = 1 - t  # [B, 1, 1]
        weighted_noise = noise_weight * noise  # [B, T, A]
        weighted_actions = t * actions  # [B, T, A]
        x_t = weighted_noise + weighted_actions  # [B, T, A]

        state_kv = self.state_ctx(state)

        context = self.encode(images, state_kv)  # per layer, keys and values [B, M * N, E, F]
        predicted_velocity = self.velocity(x_t, time, context)  # [B, T, A]
        target_velocity = actions - noise  # [B, T, A]
        error = predicted_velocity - target_velocity  # [B, T, A]
        squared_error = error.square()  # [B, T, A]
        return reduce(squared_error, "b t a -> b t", "mean")  # [B, T]

    @torch.no_grad()
    def sample_actions(self, images: Tensor, state: Tensor | None = None, noise: Tensor | None = None) -> Tensor:
        """Integrate from Gaussian noise at t=0 to an action chunk at t=1."""
        shape = (images.shape[0], self.config.chunk_size, self.config.action_dim)  # [B, T, A]
        if noise is None:
            noise = torch.randn(shape, device=images.device)  # [B, T, A]
        elif noise.shape != shape:
            raise ValueError(f"Expected noise of shape {shape}, got {tuple(noise.shape)}.")

        state_kv = self.state_ctx(state)

        context = self.encode(images, state_kv)  # per layer, keys and values [B, M * N, E, F]
        x_t = noise  # [B, T, A]
        num_steps = self.config.num_inference_steps
        # The shared OpenPI integrator runs in the opposite time direction.
        for step in range(num_steps):
            time = x_t.new_full((images.shape[0],), step / num_steps)  # [B]
            velocity = self.velocity(x_t, time, context)  # [B, T, A]
            delta = velocity / num_steps  # [B, T, A]
            x_t = x_t + delta  # [B, T, A]
        return x_t  # [B, T, A]

    def _get_vision_cache(self, pixels: Tensor) -> list[tuple[Tensor, Tensor]]:
        """Expose post-RoPE keys and unrotated values from every DINOv3 attention layer."""
        pixels = pixels.to(self.model.embeddings.patch_embeddings.weight.dtype)  # [B, 3, H, W]
        hidden = self.model.embeddings(pixels)  # [B, N, V]
        cos, sin = self.model.rope_embeddings(pixels)  # each [P, D], excluding class and register tokens
        cache = []
        layers = self.model.model.layer
        for index, layer in enumerate(layers):
            attention = layer.attention
            heads = attention.num_heads
            x = layer.norm1(hidden)  # [B, N, V]
            query = attention.q_proj(x)  # [B, N, V]
            key = attention.k_proj(x)  # [B, N, V]
            value = attention.v_proj(x)  # [B, N, V]
            query = rearrange(query, "b n (heads d) -> b heads n d", heads=heads)  # [B, heads, N, D]
            key = rearrange(key, "b n (heads d) -> b heads n d", heads=heads)  # [B, heads, N, D]
            query, key = apply_rotary_pos_emb(query, key, cos, sin)  # each [B, heads, N, D]
            cached_key = rearrange(key, "b heads n d -> b n (heads d)")  # [B, N, V]
            cached_key = self.cache_k_proj(cached_key)  # [B, N, E * F]
            cached_value = self.cache_v_proj(value)  # [B, N, E * F]
            cache.append((cached_key, cached_value))  # two [B, N, E * F] tensors per layer
            if index == len(layers) - 1:
                break

            value = rearrange(value, "b n (heads d) -> b heads n d", heads=heads)  # [B, heads, N, D]
            # DINOv3 returns output [B, N, heads, D] and attention weights [B, heads, N, N].
            output, _ = eager_attention_forward(attention, query, key, value, attention_mask=None)
            output = rearrange(output, "b n heads d -> b n (heads d)")  # [B, N, V]
            output = attention.o_proj(output)  # [B, N, V]
            attention_update = layer.layer_scale1(output)  # [B, N, V]
            hidden = hidden + attention_update  # [B, N, V]

            x = layer.norm2(hidden)  # [B, N, V]
            x = layer.mlp(x)  # [B, N, V]
            mlp_update = layer.layer_scale2(x)  # [B, N, V]
            hidden = hidden + mlp_update  # [B, N, V]
        return cache  # per layer, keys and values [B, N, E * F]

    def state_ctx(self, state: Tensor | None = None) -> list[tuple[Tensor, Tensor]] | None:
        if state is None:
            return None
        
        state = rearrange(state, "batch state -> batch 1 state")  # [B, S] → [B, 1, S]

        padding = self.config.max_state_dim - state.shape[-1]
        if padding < 0:
            raise ValueError("State dim is above max dim")
        state = F.pad(state, (0, padding))
        state_embed = self.state_embed(state)

        ctx = []
        for (k_proj, v_proj) in zip(self.state_k_proj, self.state_v_proj):
            state_k = k_proj(state_embed)
            state_v = v_proj(state_embed)
            ctx.append((state_k, state_v))

        return ctx
        
        
def _build_vision_encoder(
    source: str, checkpoint: str | Path | None, hub_kwargs: dict[str, Any] | None
) -> "DINOv3ViTModel":
    """Load pretrained DINOv3 weights once, either from the encoder or the full policy."""
    if checkpoint is None:
        encoder = DINOv3ViTModel.from_pretrained(source, attn_implementation="eager")
        encoder.train()
    else:
        # LeRobot restores every parameter from the policy's safetensors file.
        options = {"subfolder": "encoder", **(hub_kwargs or {})}
        vision = DINOv3ViTConfig.from_pretrained(checkpoint, attn_implementation="eager", **options)
        encoder = DINOv3ViTModel(vision)

    # The final block ends at its K/V projections. Retain unused parameters for
    # strict checkpoint loading and freeze them so DDP only tracks active weights.
    encoder.embeddings.mask_token.requires_grad_(False)  # [1, 1, V]
    encoder.norm.requires_grad_(False)
    last = encoder.model.layer[-1]
    last.requires_grad_(False)
    last.norm1.requires_grad_(True)
    last.attention.k_proj.requires_grad_(True)
    last.attention.v_proj.requires_grad_(True)
    return encoder

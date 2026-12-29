import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from einops import rearrange, reduce, repeat

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies import (
    VDConfig,
    get_policy_class,
    make_policy,
    make_policy_config,
    make_pre_post_processors,
)
from lerobot.policies.vd import VDModel, VDPolicy
from lerobot.processor import bind_relative_anchor, make_default_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_IMAGE, OBS_STATE
from tests.fixtures.vd import save_tiny_dinov3


def test_config_and_camera_selection():
    config = make_policy_config("vd", device="cpu")
    assert isinstance(config, VDConfig)
    assert get_policy_class(config.type) is VDPolicy
    assert config.encoder_name_or_path == "facebook/dinov3-vitl16-pretrain-lvd1689m"
    assert (config.hidden_size, config.num_heads) == (192, 6)
    assert config.action_delta_indices == list(range(16))
    assert config.n_action_steps == 8
    assert config.num_inference_steps == 10
    with pytest.raises(ValueError, match="image_key"):
        config.validate_features()
    camera = PolicyFeature(FeatureType.VISUAL, (3, 64, 64))
    config.input_features = {"observation.images.a": camera, "observation.images.b": camera}
    assert config.resolved_image_keys == ["observation.images.a", "observation.images.b"]
    config.image_key = "observation.images.b"
    with pytest.raises(ValueError, match="action"):
        config.validate_features()
    config.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (3,))}
    config.validate_features()
    assert config.resolved_image_keys == ["observation.images.b"]
    assert config.action_dim == 3


@pytest.mark.parametrize(
    "options",
    [
        {"image_keys": []},
        {"image_keys": [OBS_IMAGE, OBS_IMAGE]},
        {"image_keys": [OBS_IMAGE, "observation.images.missing"]},
        {"image_keys": [OBS_IMAGE, OBS_STATE]},
        {"image_keys": [OBS_IMAGE], "image_key": OBS_IMAGE},
    ],
)
def test_invalid_cameras(tiny_config, metadata, options):
    config = replace(tiny_config, **options)
    with pytest.raises(ValueError, match="image"):
        make_policy(config, ds_meta=metadata)


@pytest.mark.parametrize(
    "options",
    [
        {"chunk_size": 4},
        {"num_heads": 0},
        {"hidden_size": 65},
        {"hidden_size": 30, "num_heads": 6},
        {"num_inference_steps": 0},
        {"encoder_name_or_path": ""},
        {"encoder_name_or_path": None},
    ],
)
def test_invalid_config(options):
    with pytest.raises(ValueError):
        VDConfig(device="cpu", **options)


@pytest.fixture
def tiny_config(tmp_path: Path) -> VDConfig:
    return VDConfig(
        device="cpu",
        encoder_name_or_path=save_tiny_dinov3(tmp_path / "encoder"),
        hidden_size=32,
        num_heads=2,
        chunk_size=4,
        n_action_steps=2,
        num_inference_steps=3,
    )


@pytest.fixture
def metadata():
    return SimpleNamespace(
        features={
            OBS_IMAGE: {"dtype": "video", "shape": (32, 48, 3), "names": ["height", "width", "channels"]},
            OBS_STATE: {"dtype": "float32", "shape": (5,), "names": None},
            ACTION: {"dtype": "float32", "shape": (3,), "names": None},
        }
    )


@pytest.fixture
def policy(tiny_config, metadata):
    return make_policy(tiny_config, ds_meta=metadata)


@pytest.fixture
def preprocessor(policy):
    pre, _ = make_pre_post_processors(policy.config)
    return pre


def test_compile_is_opt_in(tiny_config, metadata):
    with patch.object(VDModel, "compile", autospec=True) as compile_model:
        make_policy(tiny_config, ds_meta=metadata)
        compile_model.assert_not_called()

        config = replace(tiny_config, compile_model=True, compile_mode="reduce-overhead")
        policy = make_policy(config, ds_meta=metadata)
        compile_model.assert_called_once_with(policy.model, mode="reduce-overhead")


@pytest.mark.parametrize("legacy_processors", [False, True])
def test_pretrained_encoder_and_offline_reload(
    tiny_config, metadata, tmp_path: Path, legacy_processors: bool
):
    from transformers.models.dinov3_vit import DINOv3ViTImageProcessor, DINOv3ViTModel

    source = Path(tiny_config.encoder_name_or_path)
    encoder = DINOv3ViTModel.from_pretrained(source)
    policy = make_policy(tiny_config, ds_meta=metadata)
    weights = policy.model.model.state_dict()  # parameter shapes from the pretrained encoder
    reference = encoder.state_dict()  # same shapes
    torch.testing.assert_close(weights, reference, rtol=0, atol=0)
    expert = policy.model.action_expert
    assert (expert.config.hidden_size, expert.config.num_heads) == (32, 2)
    assert len(expert.blocks) == encoder.config.num_hidden_layers == 3
    assert expert.context_k_proj.in_features == expert.context_v_proj.in_features == tiny_config.hidden_size
    images = torch.rand(2, 3, 32, 48)  # [2, 3, 32, 48]
    pre, post = make_pre_post_processors(policy.config)
    batch = pre({OBS_IMAGE: images})  # image [2, 3, 32, 32]
    pixels = batch[OBS_IMAGE]  # [2, 3, 32, 32]
    policy.eval()
    context = policy.model.encode(pixels)  # 3 layers, 1 class + 4 registers + 4 patches
    assert len(context.kv_contexts) == 3
    for key, value in context.kv_contexts:
        assert key.shape == value.shape == (2, 9, 2, 16)  # [batch, tokens, heads, channels]

    checkpoint = tmp_path / "vd"
    policy.save_pretrained(checkpoint)
    if legacy_processors:
        pre, post = make_default_pre_post_processors(policy.config)
        image_processor = DINOv3ViTImageProcessor.from_pretrained(source)
        image_processor.save_pretrained(checkpoint / "encoder")
    pre.save_pretrained(checkpoint)
    post.save_pretrained(checkpoint)
    saved_config = json.loads((checkpoint / "config.json").read_text())
    assert saved_config.keys().isdisjoint(
        {"num_layers", "image_size", "patch_size", "intermediate_size", "num_register_tokens"}
    )
    assert saved_config["encoder_name_or_path"] == str(source)
    source.rename(tmp_path / "unavailable")
    restored = VDPolicy.from_pretrained(checkpoint, local_files_only=True)
    restored_pre, _ = make_pre_post_processors(restored.config, pretrained_path=checkpoint)
    restored_batch = restored_pre({OBS_IMAGE: images})  # image [2, 3, 32, 32]
    restored_pixels = restored_batch[OBS_IMAGE]  # [2, 3, 32, 32]
    torch.testing.assert_close(restored_pixels, pixels, atol=0, rtol=0)
    restored_context = restored.model.encode(restored_pixels)  # 3 pairs of [2, 9, 2, 16]
    torch.testing.assert_close(restored_context.kv_contexts, context.kv_contexts, atol=0, rtol=0)


def test_action_expert_has_its_own_head_width(tiny_config, metadata):
    config = replace(tiny_config, hidden_size=30, num_heads=3)
    policy = make_policy(config, ds_meta=metadata)
    images = torch.rand(1, 3, 32, 48)  # [1, 3, 32, 48]
    pre, _ = make_pre_post_processors(policy.config)
    batch = pre({OBS_IMAGE: images})  # image [1, 3, 32, 32]
    pixels = batch[OBS_IMAGE]  # [1, 3, 32, 32]
    context = policy.model.encode(pixels)  # 3 pairs of [1, 9, 3, 10]
    for key, value in context.kv_contexts:
        assert key.shape == value.shape == (1, 9, 3, 10)  # [batch, tokens, heads, channels]
    chunk = policy.predict_action_chunk(batch)  # [1, 4, 3]
    assert chunk.shape == (1, 4, 3)


def test_processors(policy):
    from transformers.models.dinov3_vit import DINOv3ViTImageProcessor

    minimum = torch.zeros(3)  # [3]
    maximum = torch.full((3,), 4.0)  # [3]
    stats = {ACTION: {"min": minimum, "max": maximum}}
    pre, post = make_pre_post_processors(policy.config, dataset_stats=stats)
    image = torch.rand(3, 32, 48)  # [3, 32, 48]
    actions = torch.tensor([0.0, 2.0, 4.0])  # [3]
    batch = pre({OBS_IMAGE: image, ACTION: actions})  # image [1, 3, 32, 32], action [1, 3]
    processor = DINOv3ViTImageProcessor.from_pretrained(policy.config.encoder_name_or_path)
    reference = processor(images=image, do_rescale=False, return_tensors="pt")  # pixels [1, 3, 32, 32]
    expected_image = reference.pixel_values  # [1, 3, 32, 32]
    normalized = torch.tensor([[-1.0, 0.0, 1.0]])  # [1, 3]
    torch.testing.assert_close(batch[OBS_IMAGE], expected_image)
    torch.testing.assert_close(batch[ACTION], normalized)
    restored = post(batch[ACTION])  # [1, 3]
    expected_actions = rearrange(actions, "a -> 1 a")  # [1, 3]
    torch.testing.assert_close(restored, expected_actions)


@pytest.mark.parametrize("use_state", [False, True])
def test_relative_action_chunk_round_trip(tiny_config, metadata, use_state):
    # B = 2 samples, T = 2 targets, A = 3 commands, S = 5 state channels.
    metadata.features[ACTION]["names"] = ["arm.pos", "left_gripper.pos", "right_gripper.pos"]
    config = replace(tiny_config, use_relative_actions=True, use_state=use_state)
    policy = make_policy(config, ds_meta=metadata)
    state_min = torch.zeros(5)  # [S]
    state_max = torch.full((5,), 20.0)  # [S]
    action_min = torch.tensor([-4.0, 0.0, 0.0])  # [A], arm offsets and absolute grippers
    action_max = torch.tensor([4.0, 1.0, 1.0])  # [A]
    stats = {
        OBS_STATE: {"min": state_min, "max": state_max},
        ACTION: {"min": action_min, "max": action_max},
    }
    pre, post = make_pre_post_processors(policy.config, dataset_stats=stats)
    image = torch.rand(2, 3, 32, 48)  # [B, RGB, height, width]
    state = torch.tensor([[10.0, 1.0, 0.5, 0.0, 0.0], [5.0, 0.5, 1.0, 0.0, 0.0]])  # [B, S]
    actions = torch.tensor(
        [[[12.0, 0.5, 1.0], [6.0, 0.0, 0.5]], [[5.0, 1.0, 0.0], [9.0, 0.5, 0.5]]]
    )  # [B, T, A]
    batch = pre({OBS_IMAGE: image, OBS_STATE: state, ACTION: actions})  # [B, S] and [B, T, A]
    expected = torch.tensor(
        [[[0.5, 0.0, 1.0], [-1.0, -1.0, 0.0]], [[0.0, 1.0, -1.0], [1.0, 0.0, 0.0]]]
    )  # [B, T, A], subtract the same raw state across T before normalization
    torch.testing.assert_close(batch[ACTION], expected)  # [B, T, A]
    restored = post(batch[ACTION])  # [B, T, A]
    torch.testing.assert_close(restored, actions)  # [B, T, A]


def test_relative_action_queue_after_reload(tiny_config, metadata, tmp_path):
    # B = 1 sample, T = 4 predictions, A = 3 commands, S = 5 state channels.
    metadata.features[ACTION]["names"] = ["arm.pos", "gripper.pos", "wrist.pos"]
    config = replace(tiny_config, use_relative_actions=True, relative_exclude_joints=["wrist"])
    policy = make_policy(config, ds_meta=metadata)
    pre, post = make_pre_post_processors(config)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    pre, post = make_pre_post_processors(config, pretrained_path=tmp_path)
    assert bind_relative_anchor(policy, pre) is not None

    image = torch.rand(3, 32, 48)  # [RGB, height, width]
    start = torch.tensor([10.0, 2.0, 3.0, 0.0, 0.0])  # [S]
    moved = torch.tensor([20.0, 5.0, 7.0, 0.0, 0.0])  # [S]
    chunk = torch.ones(1, 4, 3)  # [B, T, A]
    first = torch.tensor([[11.0, 3.0, 1.0]])  # [B, A]
    next_chunk = torch.tensor([[21.0, 6.0, 1.0]])  # [B, A]
    with patch.object(policy, "predict_action_chunk", return_value=chunk):
        # Only two actions are served from each prediction. Refresh the reference on tick three.
        for state, expected in [(start, first), (moved, first), (moved, next_chunk)]:
            batch = pre({OBS_IMAGE: image, OBS_STATE: state})  # [S] -> [B, S]
            relative = policy.select_action(batch)  # [B, A]
            absolute = post(relative)  # [B, A]
            torch.testing.assert_close(absolute, expected)  # [B, A]
    with pytest.raises(ValueError, match="observation.state"):
        pre({OBS_IMAGE: image})  # [RGB, height, width] without a state reference
    pre.reset()
    with pytest.raises(RuntimeError, match="no state has been cached"):
        post(relative)  # [B, A]


def test_relative_actions_require_state(tiny_config, metadata):
    del metadata.features[OBS_STATE]
    config = replace(tiny_config, use_relative_actions=True)
    with pytest.raises(ValueError, match="observation.state"):
        make_policy(config, ds_meta=metadata)


@pytest.mark.parametrize("legacy", [False, True])
def test_relative_finetuning_overrides(tiny_config, metadata, tmp_path, legacy):
    # B = 1 sample, A = 3 commands, S = 5 state channels.
    metadata.features[ACTION]["names"] = ["arm.pos", "gripper.pos", "wrist.pos"]
    policy = make_policy(tiny_config, ds_meta=metadata)
    if legacy:
        from transformers.models.dinov3_vit import DINOv3ViTImageProcessor

        pre, post = make_default_pre_post_processors(policy.config)
        processor = DINOv3ViTImageProcessor.from_pretrained(tiny_config.encoder_name_or_path)
        processor.save_pretrained(tmp_path / "encoder")
    else:
        pre, post = make_pre_post_processors(policy.config)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    config = replace(policy.config, use_relative_actions=True, relative_exclude_joints=[])
    options = {"enabled": True, "exclude_joints": [], "action_names": config.action_feature_names}
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=tmp_path,
        preprocessor_overrides={"relative_actions_processor": options},
        postprocessor_overrides={"absolute_actions_processor": {"enabled": True}},
    )
    image = torch.rand(3, 32, 48)  # [RGB, height, width]
    state = torch.tensor([10.0, 1.0, 2.0, 0.0, 0.0])  # [S]
    actions = torch.tensor([[12.0, 0.0, 5.0]])  # [B, A]
    batch = pre({OBS_IMAGE: image, OBS_STATE: state, ACTION: actions})  # [B, S] and [B, A]
    expected = torch.tensor([[2.0, -1.0, 3.0]])  # [B, A], including the gripper
    torch.testing.assert_close(batch[ACTION], expected)  # [B, A]
    restored = post(batch[ACTION])  # [B, A]
    torch.testing.assert_close(restored, actions)  # [B, A]


def test_multi_camera_cache(tiny_config, metadata):
    # B = 2 samples, M = 3 cameras, N = 9 tokens per view, D = 32 projected channels.
    keys = ["observation.images.head", "observation.images.left", "observation.images.right"]
    image = metadata.features.pop(OBS_IMAGE)
    metadata.features.update(dict.fromkeys(keys, image))
    policy = make_policy(tiny_config, ds_meta=metadata)
    policy.eval()
    pre, _ = make_pre_post_processors(policy.config)
    frames = {key: torch.rand(2, 3, 32, 48) for key in reversed(keys)}  # M images [B, 3, 32, 48]
    batch = pre(frames)  # M images [B, 3, 32, 32]
    model = policy.model
    expert = model.action_expert
    with (
        patch.object(model, "_get_vision_cache", wraps=model._get_vision_cache) as encode,
        patch.object(expert, "prepare_context", wraps=expert.prepare_context) as prepare,
    ):
        chunk = policy.predict_action_chunk(batch)  # [B, 4, 3]
    assert chunk.shape == (2, 4, 3)
    encode.assert_called_once()
    assert encode.call_args.args[0].shape == (6, 3, 32, 32)  # [B * M, 3, 32, 32]
    cache = prepare.call_args.kwargs["encoder_kv_states"]  # per layer, two [B, M * N, D] tensors
    for camera, key in enumerate(keys):
        reference = model._get_vision_cache(batch[key])  # [B, 3, 32, 32] -> per layer, two [B, N, D]
        identity = model.camera_embeddings[:, camera]  # [1, M, 1, D] -> [1, 1, D]
        for fused, single in zip(cache, reference, strict=True):
            for tokens, original in zip(fused, single, strict=True):
                views = rearrange(
                    tokens, "batch (camera token) width -> batch camera token width", camera=3
                )  # [B, M, N, D]
                actual = views[:, camera]  # [B, M, N, D] -> [B, N, D]
                expected = original + identity  # [B, N, D], broadcast over batch and tokens
                torch.testing.assert_close(actual, expected)


def _enable_image_conditioning(policy: VDPolicy) -> None:
    """Open the zero-initialized action gates so the tests depend on the vision cache."""
    expert = policy.model.action_expert
    for block in expert.blocks:
        torch.nn.init.normal_(block.modulation.linear.weight, std=0.02)  # [9 * 32, 32]
    torch.nn.init.normal_(expert.final_layer.linear.weight, std=0.02)  # [3, 32]


def test_multi_camera_training_and_reload(tiny_config, metadata, tmp_path: Path):
    # B = 2 samples, M = 2 cameras of different resolutions, T = 4 steps, A = 3 actions.
    wrist = "observation.images.wrist"
    metadata.features[wrist] = {**metadata.features[OBS_IMAGE], "shape": (48, 64, 3)}
    config = replace(tiny_config, image_keys=[wrist, OBS_IMAGE])
    policy = make_policy(config, ds_meta=metadata)
    _enable_image_conditioning(policy)
    pre, post = make_pre_post_processors(config)
    scene = torch.rand(2, 3, 32, 48)  # [B, 3, 32, 48]
    closeup = torch.rand(2, 3, 48, 64)  # [B, 3, 48, 64]
    actions = torch.randn(2, 4, 3)  # [B, T, A]
    frames = {OBS_IMAGE: scene, wrist: closeup, ACTION: actions}
    batch = pre(frames)  # M images [B, 3, 32, 32], actions [B, T, A]
    assert batch[wrist].shape == batch[OBS_IMAGE].shape == (2, 3, 32, 32)
    loss, _ = policy(batch)  # scalar
    loss.backward()
    gradients = policy.model.camera_embeddings.grad  # [1, M, 1, 32]
    magnitude = gradients.abs()  # [1, M, 1, 32]
    per_camera = reduce(magnitude, "1 camera 1 width -> camera", "sum")  # [M]
    has_gradient = per_camera > 0  # [M]
    assert reduce(has_gradient, "camera ->", "all")  # scalar

    policy.save_pretrained(tmp_path)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    restored = VDPolicy.from_pretrained(tmp_path, local_files_only=True)
    assert restored.image_keys == [wrist, OBS_IMAGE]
    restored_pre, _ = make_pre_post_processors(restored.config, pretrained_path=tmp_path)
    restored_batch = restored_pre(frames)  # M images [B, 3, 32, 32], actions [B, T, A]
    noise = torch.randn_like(actions)  # [B, T, A]
    expected = policy.predict_action_chunk(batch, noise=noise)  # [B, T, A]
    actual = restored.predict_action_chunk(restored_batch, noise=noise)  # [B, T, A]
    torch.testing.assert_close(actual, expected)  # [B, T, A]


@pytest.mark.parametrize("padding", ["none", "partial", "all"])
def test_flow_loss_and_backward(policy, preprocessor, padding):
    images = torch.rand(2, 3, 32, 48)  # [2, 3, 32, 48]
    actions = torch.randn(2, 4, 3)  # [2, 4, 3]
    batch = {OBS_IMAGE: images, ACTION: actions}
    if padding == "partial":
        batch["action_is_pad"] = torch.tensor(
            [[False, False, False, True], [False, True, True, True]]
        )  # [2, 4]
    elif padding == "all":
        batch["action_is_pad"] = torch.ones(2, 4, dtype=torch.bool)  # [2, 4]

    # The expert's zero-initialized final projection makes the first loss analytically predictable.
    noise = torch.randn_like(actions)  # [2, 4, 3]
    processed = preprocessor(batch)  # image [2, 3, 32, 32], action [2, 4, 3]
    with patch("torch.randn_like", return_value=noise):
        loss, _ = policy(processed)  # scalar
    if padding == "all":
        assert loss.item() == 0
        return
    target = actions - noise  # [2, 4, 3]
    error = target.square()  # [2, 4, 3]
    if padding == "partial":
        valid = ~batch["action_is_pad"]  # [2, 4]
        error = error[valid]  # [4 valid steps, 3]
    expected = reduce(error, "... ->", "mean")  # scalar
    torch.testing.assert_close(loss, expected)

    loss.backward()
    for parameter in policy.get_optim_params():
        assert parameter.grad is not None
        finite = torch.isfinite(parameter.grad)  # same shape as the parameter
        assert reduce(finite, "... ->", "all")  # scalar
    grad = policy.model.action_expert.final_layer.linear.weight.grad  # [3, 32]
    magnitude = grad.abs()  # [3, 32]
    total = reduce(magnitude, "action hidden ->", "sum")  # scalar
    assert total > 0


def test_euler_sampling_and_action_queue(policy, preprocessor):
    def mock_velocity(x, t, cond):
        time = rearrange(t, "b -> b 1 1")  # [2, 1, 1]
        return x + time  # [2, 4, 3]

    images = torch.rand(2, 3, 32, 48)  # [2, 3, 32, 48]
    batch = preprocessor({OBS_IMAGE: images})  # image [2, 3, 32, 32]
    noise = torch.randn(2, 4, 3)  # [2, 4, 3]
    expected = noise  # [2, 4, 3]
    for step in range(3):
        velocity = expected + step / 3  # [2, 4, 3]
        delta = velocity / 3  # [2, 4, 3]
        expected = expected + delta  # [2, 4, 3]

    with patch.object(policy.model, "velocity", side_effect=mock_velocity) as predict_velocity:
        first = policy.select_action(batch, noise=noise)  # [2, 3]
        assert policy.count_queued_actions() == 1
        second = policy.select_action(batch)  # [2, 3]
        assert predict_velocity.call_count == 3
        expected_first = expected[:, 0]  # [2, 3]
        expected_second = expected[:, 1]  # [2, 3]
        torch.testing.assert_close(first, expected_first)
        torch.testing.assert_close(second, expected_second)
        assert policy.count_queued_actions() == 0
        policy.select_action(batch)  # [2, 3]
        assert predict_velocity.call_count == 6
        policy.reset()
        assert policy.count_queued_actions() == 0


def test_image_conditioning_and_checkpoint_round_trip(policy, tmp_path: Path):
    _enable_image_conditioning(policy)
    images = torch.randint(256, (2, 3, 32, 48), dtype=torch.uint8)  # [2, 3, 32, 48]
    shared_noise = torch.randn(4, 3)  # [4, 3]
    noise = repeat(shared_noise, "t a -> b t a", b=2)  # [2, 4, 3]
    pre, post = make_pre_post_processors(policy.config)
    batch = pre({OBS_IMAGE: images})  # image [2, 3, 32, 32]
    chunk = policy.predict_action_chunk(batch, noise=noise)  # [2, 4, 3]
    assert chunk.shape == (2, 4, 3)
    first = chunk[0]  # [4, 3]
    second = chunk[1]  # [4, 3]
    assert not torch.allclose(first, second)
    policy.save_pretrained(tmp_path)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    restored = get_policy_class("vd").from_pretrained(tmp_path, strict=True)
    float_images = images.float()  # [2, 3, 32, 48]
    scaled_images = float_images / 255  # [2, 3, 32, 48]
    restored_pre, _ = make_pre_post_processors(restored.config, pretrained_path=tmp_path)
    restored_batch = restored_pre({OBS_IMAGE: scaled_images})  # image [2, 3, 32, 32]
    actual = restored.predict_action_chunk(restored_batch, noise=noise)  # [2, 4, 3]
    torch.testing.assert_close(actual, chunk)

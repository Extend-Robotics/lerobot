from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import RobotObservation
from lerobot.processor import (
    ObservationProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStepRegistry,
    load_pretrained_policy_processors,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)
from lerobot.utils.import_utils import _transformers_available, require_package

from .configuration_vd import VDConfig

if TYPE_CHECKING or _transformers_available:
    from transformers.models.dinov3_vit import DINOv3ViTImageProcessor


@ProcessorStepRegistry.register("vd_dinov3_image_processor")
class VDDINOv3ImageProcessorStep(ObservationProcessorStep):
    """Prepare the selected RGB camera for the DINOv3 vision encoder."""

    def __init__(self, image_key: str, processor_config: dict[str, Any]) -> None:
        require_package("transformers", extra="vd")
        self.image_key = image_key
        self.image_processor = DINOv3ViTImageProcessor.from_dict(processor_config)

    def observation(self, observation: RobotObservation) -> RobotObservation:
        # B is the batch, H and W are the input size, and H_out and W_out are the processed size.
        images = observation[self.image_key]  # [B, 3, H, W]
        inputs = self.image_processor(
            images=images,
            do_rescale=images.dtype == torch.uint8,
            input_data_format="channels_first",
            return_tensors="pt",
        )  # pixel_values [B, 3, H_out, W_out]
        observation[self.image_key] = inputs.pixel_values  # [B, 3, H_out, W_out]
        return observation

    def get_config(self) -> dict[str, Any]:
        return {"image_key": self.image_key, "processor_config": self.image_processor.to_dict()}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        observations = features.get(PipelineFeatureType.OBSERVATION, {})
        image = observations.get(self.image_key)
        processor = self.image_processor
        if processor.do_center_crop:
            size = processor.crop_size
        elif processor.do_resize:
            size = processor.size
        else:
            return features
        if image is None or size is None or not {"height", "width"} <= size.keys():
            return features
        resized = replace(image, shape=(image.shape[0], size["height"], size["width"]))
        return {**features, PipelineFeatureType.OBSERVATION: {**observations, self.image_key: resized}}


def make_vd_pre_post_processors(
    config: VDConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Prepare DINOv3 pixels and scale actions to and from network units."""
    require_package("transformers", extra="vd")
    processor = DINOv3ViTImageProcessor.from_pretrained(config.encoder_name_or_path)
    cameras = [VDDINOv3ImageProcessorStep(key, processor.to_dict()) for key in config.resolved_image_keys]
    steps = make_default_policy_processor_steps(config, dataset_stats, normalizer_device=config.device)
    return make_policy_processor_pipelines(
        input_steps=[
            steps.rename_observations,
            steps.add_batch_dim,
            steps.to_device,
            steps.normalize,
            *cameras,
        ],
        output_steps=[steps.unnormalize, steps.to_cpu],
    )


def make_vd_pre_post_processors_from_pretrained(
    config: VDConfig,
    pretrained_path: str | Path,
    *,
    revision: str | None,
    preprocessor_overrides: dict[str, Any] | None,
    postprocessor_overrides: dict[str, Any] | None,
    preprocessor_config_filename: str,
    postprocessor_config_filename: str,
    **kwargs: Any,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    pre, post = load_pretrained_policy_processors(
        pretrained_path,
        revision=revision,
        preprocessor_overrides=preprocessor_overrides,
        postprocessor_overrides=postprocessor_overrides,
        preprocessor_config_filename=preprocessor_config_filename,
        postprocessor_config_filename=postprocessor_config_filename,
    )
    # Older policies bundled the image processor under encoder/ and ran it in the model.
    if not any(isinstance(step, VDDINOv3ImageProcessorStep) for step in pre.steps):
        require_package("transformers", extra="vd")
        processor = DINOv3ViTImageProcessor.from_pretrained(
            pretrained_path, subfolder="encoder", revision=revision
        )
        pre.steps.extend(
            VDDINOv3ImageProcessorStep(key, processor.to_dict()) for key in config.resolved_image_keys
        )
    return pre, post

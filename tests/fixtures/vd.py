from pathlib import Path

import pytest


def save_tiny_dinov3(directory: Path) -> str:
    """Create a local Hugging Face checkpoint so tests need no gated Hub access."""
    pytest.importorskip("transformers")
    from transformers.models.dinov3_vit import DINOv3ViTConfig, DINOv3ViTImageProcessor, DINOv3ViTModel

    vision = DINOv3ViTConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=3,
        intermediate_size=96,
        image_size=32,
        patch_size=16,
        num_register_tokens=4,
    )
    encoder = DINOv3ViTModel(vision)
    encoder.save_pretrained(directory)
    processor = DINOv3ViTImageProcessor(size={"height": 32, "width": 32}, image_mean=[0.1, 0.2, 0.3])
    processor.save_pretrained(directory)
    return str(directory)

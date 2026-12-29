# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest.mock import MagicMock, call

import pytest
import torch
from PIL import Image

from examples.dataset.inspect_dataset import inspect_dataset


@pytest.mark.parametrize(
    "length, options, offsets",
    [
        (9, {}, [0, 8]),
        (9, {"frames_per_episode": 5}, [0, 2, 4, 6, 8]),
        (8, {"frames_per_episode": 3}, [0, 4, 7]),
        (9, {"frames_per_episode": 1}, [0]),
        (3, {"frames_per_episode": 5}, [0, 1, 2]),
        (1, {"frames_per_episode": 5}, [0]),
    ],
)
def test_episode_previews(tmp_path, length, options, offsets):
    start = 10
    dataset = MagicMock()
    dataset.fps = 30
    dataset.features = {"observation.state": {}}
    dataset.meta.camera_keys = ["front", "wrist"]
    dataset.meta.episodes = [
        {"episode_index": 7, "dataset_from_index": start, "dataset_to_index": start + length}
    ]
    # T = episode length, D = state dimensions (1).
    states = [[0.0]] * length  # (T, D)
    dataset.select_columns.return_value.__getitem__.return_value = {"observation.state": states}

    def read_frame(index):
        # C = RGB channels (3), H = height (8), W = width (320).
        image = torch.full((3, 8, 320), index, dtype=torch.uint8)  # (C, H, W)
        return {"front": image, "wrist": image}  # (C, H, W) per camera

    dataset.__getitem__.side_effect = read_frame
    assert inspect_dataset(dataset, tmp_path, **options) == 2
    assert dataset.__getitem__.call_args_list == [call(start + offset) for offset in offsets]
    for camera in dataset.meta.camera_keys:
        with Image.open(tmp_path / camera / "episode_000007.png") as preview:
            assert preview.width == 320 * len(offsets)
            for column, offset in enumerate(offsets):
                assert preview.getpixel((column * 320, preview.height - 1)) == (start + offset,) * 3


@pytest.mark.parametrize("count", [0, -1])
def test_reject_invalid_frame_count(tmp_path, count):
    with pytest.raises(ValueError, match="Frames per episode must be positive"):
        inspect_dataset(MagicMock(), tmp_path, frames_per_episode=count)

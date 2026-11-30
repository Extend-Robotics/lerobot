import numpy as np
from datasets import Dataset as HFDataset
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_pil_image
from lerobot.datasets import LeRobotDataset





class SuccessDataset(Dataset):
    def __init__(self, source, indices):
        self.source = source
        self.indices = list(indices)

    def as_hf_dataset(self):
        # Only row positions live in Arrow. Images and conversations are built
        # on demand by the transform, including batched DataLoader access.
        return HFDataset.from_dict(
            {"sample_index": list(range(len(self)))}
        ).with_transform(self._transform_batch)

    def _transform_batch(self, batch):
        samples = [self[index] for index in batch["sample_index"]]
        return {
            key: [sample[key] for sample in samples]
            for key in ("images", "prompt", "completion")
        }

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        sample = self.source[int(self.indices[index])]
        reward = float(sample["next.reward"].item())

        return {
            "images": [
                to_pil_image(sample["observation.images.front"]).convert("RGB"),
                to_pil_image(sample["observation.images.realsense"]).convert("RGB"),
            ],
            "prompt": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Front camera:"},
                    {"type": "image"},
                    {"type": "text", "text": "RealSense camera:"},
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": (
                            f"Task: {sample['task']}. "
                            "Is the task successfully completed now? "
                            "Answer success if completed; otherwise answer fail. "
                            "Reply with exactly one word."
                        ),
                    },
                ],
            }],
            "completion": [{
                "role": "assistant",
                "content": [{
                    "type": "text",
                    "text": "success" if reward == 1 else "fail",
                }],
            }],
        }

def create_datasets(repo_id: str, root: str): 
    source = LeRobotDataset(
        repo_id=repo_id,
        root=root,
        video_backend="pyav",
    )
    # Split by episode without decoding images.
    raw = source.hf_dataset.select_columns(
        ["episode_index", "next.reward"]
    ).with_format(None)

    episode_ids = np.asarray(raw["episode_index"]).reshape(-1)
    rewards = np.asarray(raw["next.reward"]).reshape(-1)
    assert np.isin(rewards, [0, 1]).all()

    rng = np.random.default_rng(42)
    episodes = np.unique(episode_ids)
    rng.shuffle(episodes)

    validation_episodes = episodes[:max(1, round(len(episodes) * 0.1))]
    is_validation = np.isin(episode_ids, validation_episodes)

    # Preserve the current training and validation sample distributions.
    positive = np.flatnonzero(~is_validation & (rewards == 1))
    negative = np.flatnonzero(~is_validation & (rewards == 0))
    # negative = rng.choice(
    #     negative,
    #     size=min(len(negative), len(positive)),
    #     replace=False,
    # )

    train_dataset = SuccessDataset(source, np.concatenate([positive, negative]))
    eval_dataset = SuccessDataset(source, np.flatnonzero(is_validation))
    return train_dataset.as_hf_dataset(), eval_dataset.as_hf_dataset()

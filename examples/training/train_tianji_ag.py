"""One offline Advantage Guidance round for the Tianji VD checkpoint.

From the LeRobot checkout run
    uv run --no-sync python examples/training/train_tianji_ag.py [--smoke]

Full runs log to the base config's W&B project. Set WANDB_NAME to name an
experiment or WANDB_MODE=offline to log locally. Smoke tests stay offline.

Use full, non-overlapping chunks aligned to episode ends so terminal rewards
are never padded or dropped. Only labeled rollouts teach Q and V. The actor
also sees the merged demonstrations and corrections. No simulator selection.

Axes: B batch, T 30 actions, A 16 joints/grippers, M 3 cameras, H/W image size,
P concatenated VD tokens, D VD expert width, C critic width, S = P + state token,
K 8 candidates, R 101 return bins, N stored chunks, L labeled chunks.
"""

import argparse
import copy
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
from einops import rearrange, reduce, repeat
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.molmoact2.molmoact2_hf_model.modeling_molmoact2 import ActionExpert, ActionExpertContext
from lerobot.policies.vd import VDConfig, VDModel, VDPolicy

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/vd_tianji_belt_color.json"
BATCH, MICRO, LR = 256, 16, 5e-5
GAMMA, TAU = 0.99, 0.005
SEED, EXPECTILE, LABEL_STD = 974491, 0.9, 0.1
WIDTH, BINS, PROPOSALS = 192, 101, 7
Cache = list[tuple[Tensor, Tensor]]  # one key/value pair [B, P, D] per vision layer


def chunk_starts(start: int, end: int, horizon: int) -> range:
    """Drop the incomplete prefix and keep the final full chunk, even on failure."""
    return range(start + (end - start) % horizon, end, horizon)


def load_data(
    root: Path, policy: VDPolicy, preprocess: Callable, smoke: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Keep the resized views in memory. Rollouts come first in chronological order."""
    horizon = policy.config.chunk_size
    if horizon != policy.config.n_action_steps:
        raise ValueError("This prototype expects VD to execute its entire chunk.")
    offsets = [i / 30 for i in range(horizon)]
    rollouts = root.parent / "rollout_vd_tianji_belt_labeled"
    loaders = []
    terminal = []
    for path in (rollouts, root):
        delta = {"action": offsets}
        if path == rollouts:
            delta["success"] = offsets
        data = LeRobotDataset(f"local/{path.name}", root=path, delta_timestamps=delta, return_uint8=True)
        indices = []
        for ep in data.meta.episodes:
            end = ep["dataset_to_index"]
            starts = chunk_starts(ep["dataset_from_index"], end, horizon)
            indices.extend(starts)
            if path == rollouts:
                terminal.extend(i + horizon == end for i in starts)
            if smoke and len(indices) >= MICRO:
                break
        if smoke and path == root:
            indices = indices[:MICRO]
        loaders.append(DataLoader(data, sampler=indices, batch_size=MICRO, num_workers=2))
        print(f"{path.name} — {len(indices)} chunks")

    n = sum(len(loader.sampler) for loader in loaders)
    images = torch.empty(n, 3, 3, 224, 224, device="cuda", dtype=torch.bfloat16)  # [N, M, 3, H, W]
    actions, states, successes = [], [], []
    offset = 0
    for loader in loaders:
        for raw in tqdm(loader, desc="Reading cameras"):
            if "success" in raw:
                success = raw["success"][:, -1]  # [B, T] -> [B], labeled only on the last frame
                successes.append(success)
            batch = preprocess(raw)  # VD pixels [B, 3, H, W] per camera and min-max actions [B, T, A]
            pixels = policy._images(batch)  # [B, M, 3, H, W]
            images[offset : offset + len(pixels)] = pixels  # [B, M, 3, H, W] -> BF16
            offset += len(pixels)
            actions.append(batch["action"])  # [B, T, A]
            states.append(batch["observation.state"])  # [B, A]

    chunks = torch.cat(actions)  # [N, T, A]
    state = torch.cat(states)  # [N, A]
    success = torch.cat(successes)  # [L]
    reward = success.to(device="cuda", dtype=torch.float32)  # [L]
    returns = reward * GAMMA ** (horizon - 1)  # [L]
    done = torch.tensor(terminal, device="cuda")  # [L]
    discounts = torch.where(done, 0.0, GAMMA**horizon)  # [L], failures also terminate
    return images, state, chunks, returns, discounts


def decoder() -> nn.TransformerDecoder:
    layer = nn.TransformerDecoderLayer(
        WIDTH, 6, 4 * WIDTH, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerDecoder(layer, 8, norm=nn.LayerNorm(WIDTH))


class QHead(nn.Module):
    def __init__(self, cfg: VDConfig):
        super().__init__()
        self.action = nn.Linear(cfg.action_dim, WIDTH)
        position = torch.empty(1, cfg.chunk_size, WIDTH)  # [1, T, C]
        nn.init.normal_(position, std=0.02)  # [1, T, C]
        self.position = nn.Parameter(position)  # [1, T, C]
        self.decoder = decoder()
        self.head = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, BINS))

    def forward(self, context: Tensor, chunk: Tensor) -> Tensor:
        query = self.action(chunk)  # [B, T, A] -> [B, T, C]
        query = query + self.position  # [B, T, C], broadcast across B
        decoded = self.decoder(query, context)  # [B, T, C] attends to [B, S, C]
        pooled = reduce(decoded, "batch time width -> batch width", "mean")  # [B, C]
        return self.head(pooled)  # [B, R]


class TwinQ(nn.Module):
    """Use frozen VD image features and replace PushT XY with a full robot state token."""

    def __init__(self, cfg: VDConfig):
        super().__init__()
        self.visual = nn.Linear(cfg.hidden_size, WIDTH)
        self.robot = nn.Linear(cfg.action_dim, WIDTH)
        self.heads = nn.ModuleList([QHead(cfg), QHead(cfg)])

    def encode(self, views: Tensor, state: Tensor) -> Tensor:
        patches = self.visual(views)  # [B, P, D] -> [B, P, C]
        robot = self.robot(state)  # [B, A] -> [B, C]
        token = rearrange(robot, "batch width -> batch 1 width")  # [B, 1, C]
        return torch.cat((patches, token), dim=1)  # [B, S, C]

    def forward(self, context: Tensor, chunk: Tensor) -> Tensor:
        first = self.heads[0](context, chunk)  # [B, S, C], [B, T, A] -> [B, R]
        second = self.heads[1](context, chunk)  # [B, R]
        return torch.stack((first, second))  # [2, B, R]


class Critic(nn.Module):
    def __init__(self, cfg: VDConfig):
        super().__init__()
        self.q = TwinQ(cfg)
        self.target = copy.deepcopy(self.q)
        self.target.requires_grad_(False)
        self.v = decoder()
        self.value_head = nn.Linear(WIDTH, 1)
        query = torch.empty(1, WIDTH)  # [1, C]
        nn.init.normal_(query, std=0.02)  # [1, C]
        self.query = nn.Parameter(query)  # [1, C]
        bins = torch.linspace(0, 1, BINS)  # [R]
        self.register_buffer("bins", bins)

    def value(self, context: Tensor) -> Tensor:
        query = repeat(self.query, "token width -> batch token width", batch=len(context))  # [B, 1, C]
        decoded = self.v(query, context)  # [B, 1, C] attends to [B, S, C]
        value = self.value_head(decoded)  # [B, 1, 1]
        scalar = rearrange(value, "batch 1 1 -> batch")  # [B]
        return scalar.float()  # [B]

    def score(self, context: Tensor, chunk: Tensor) -> Tensor:
        logits = self.target(context, chunk)  # [B, S, C], [B, T, A] -> [2, B, R]
        probs = logits.softmax(dim=-1, dtype=torch.float32)  # [2, B, R]
        weighted = probs * self.bins  # [2, B, R], broadcast over heads and B
        values = reduce(weighted, "head batch bin -> head batch", "sum")  # [2, B]
        return reduce(values, "head batch -> batch", "min")  # [B]

    def loss(
        self, views: Tensor, state: Tensor, chunks: Tensor, returns: Tensor, discounts: Tensor, ids: Tensor
    ) -> dict[str, Tensor]:
        """Categorical TD targets for both Qs and 0.9 expectile regression for V."""
        current = views[ids]  # [L, P, D] indexed by [B] -> [B, P, D]
        robot = state[ids]  # [N, A] -> [B, A]
        chunk = chunks[ids]  # [N, T, A] -> [B, T, A]
        context = self.q.encode(current, robot)  # [B, S, C]
        logits = self.q(context, chunk)  # [2, B, R]
        with torch.no_grad():
            discount = discounts[ids]  # [L] -> [B]
            continuing = discount > 0  # [B]
            next_ids = ids + continuing  # [B], terminal rows point to themselves with zero discount
            next_views = views[next_ids]  # [L, P, D] -> [B, P, D]
            next_state = state[next_ids]  # [N, A] -> [B, A]
            following = self.q.encode(next_views, next_state)  # [B, S, C]
            bootstrap = self.value(following)  # [B]
            future = discount * bootstrap  # [B]
            reward = returns[ids]  # [L] -> [B]
            target = reward + future  # [B]
            bounded = target.clamp(0, 1)  # [B]
            column = rearrange(bounded, "batch -> batch 1")  # [B, 1]
            distance = column - self.bins  # [B, 1] - [R] -> [B, R]
            scaled = distance * (BINS - 1)  # [B, R]
            squared = scaled.square()  # [B, R]
            gaussian = -0.5 * squared  # [B, R]
            probs = gaussian.softmax(dim=-1)  # [B, R]
            frozen = self.target.encode(current, robot)  # [B, S, C]
            score = self.score(frozen, chunk)  # [B]

        q1, q2 = logits.unbind()  # two [B, R]
        first = nn.functional.cross_entropy(q1, probs)  # scalar
        second = nn.functional.cross_entropy(q2, probs)  # scalar
        q_loss = first + second  # scalar
        value = self.value(context)  # [B]
        delta = score - value  # [B]
        positive = delta >= 0  # [B]
        weight = torch.where(positive, EXPECTILE, 1 - EXPECTILE)  # [B]
        error = delta.square()  # [B]
        weighted = weight * error  # [B]
        v_loss = weighted.mean()  # scalar
        loss = q_loss + v_loss  # scalar
        q_mean = score.mean()  # [B] -> scalar
        v_mean = value.mean()  # [B] -> scalar
        return {"loss": loss, "q_loss": q_loss, "v_loss": v_loss, "q_mean": q_mean, "v_mean": v_mean}


def prepare(expert: ActionExpert, cache: Cache) -> ActionExpertContext:
    keys = cache[0][0]  # [B, P, D]
    return expert.prepare_context(
        encoder_kv_states=cache,
        batch_size=len(keys),
        seq_len=expert.config.max_action_horizon,
        device=keys.device,
        dtype=keys.dtype,
    )  # per layer, two [B, P, heads, D/heads] tensors


class Residual(ActionExpert):
    """A fresh VD expert with its own KV projections and an additive advantage embedding."""

    def __init__(self, base: VDModel):
        expert = base.action_expert
        width = expert.hidden_size
        super().__init__(
            expert.config, llm_dim=expert.llm_dim, llm_kv_dim=width, llm_num_layers=len(expert.blocks)
        )
        self.advantage = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x: Tensor, time: Tensor, context: ActionExpertContext, label: Tensor) -> Tensor:
        column = rearrange(label, "batch -> batch 1")  # [B] -> [B, 1]
        advantage = self.advantage(column)  # [B, D]
        step = self._time_conditioning(time)  # [B] -> [B, D]
        condition = step + advantage  # [B, D]
        hidden = self.action_embed(x)  # [B, T, A] -> [B, T, D]
        for block, kv in zip(self.blocks, context.kv_contexts, strict=True):
            hidden = block(hidden, condition, cross_kv=kv, rope_cache=context.rope_cache)  # [B, T, D]
        return self.final_layer(hidden, condition)  # [B, T, A]


@torch.no_grad()
def sample(
    base: VDModel,
    context: ActionExpertContext,
    noise: Tensor,
    residual: Residual | None = None,
    residual_context: ActionExpertContext | None = None,
    weight: float = 0.0,
) -> Tensor:
    """Euler sampling in VD units. Guidance uses the difference between +1 and -1 residuals."""
    x = noise  # [B, T, A]
    steps = base.config.num_inference_steps
    for i in range(steps):
        time = x.new_full((len(x),), i / steps)  # [B]
        velocity = base.velocity(x, time, context)  # [B, T, A]
        if weight:
            if residual is None or residual_context is None:
                raise ValueError("Guidance needs the residual and its prepared context.")
            high = torch.ones_like(time)  # [B]
            low = -high  # [B]
            good = residual(x, time, residual_context, high)  # [B, T, A]
            bad = residual(x, time, residual_context, low)  # [B, T, A]
            difference = good - bad  # [B, T, A]
            correction = weight * difference  # [B, T, A]
            velocity = velocity + correction  # [B, T, A]
        delta = velocity / steps  # [B, T, A]
        x = x + delta  # [B, T, A]
    return x  # [B, T, A]


def labels(scores: Tensor) -> Tensor:
    """V is constant within each row, so centering Q also centers the advantages."""
    std, mean = torch.std_mean(scores, dim=1, correction=0, keepdim=True)  # [B, K] -> two [B, 1]
    centered = scores - mean  # [B, K], broadcast across K
    scale = std + 1e-4  # [B, 1]
    return centered / scale  # [B, K], broadcast across K


@torch.no_grad()
def candidates(
    base: VDModel, critic: Critic, images: Tensor, states: Tensor, chunks: Tensor
) -> tuple[Tensor, Tensor]:
    proposals, advantages = [], []
    for start in tqdm(range(0, len(images), MICRO), desc="Labeling candidates"):
        rows = slice(start, start + MICRO)
        pixels = images[rows]  # [N, M, 3, H, W] -> [B, M, 3, H, W]
        cache = base.encode_views(pixels)  # per layer, two [B, P, D]
        context = prepare(base.action_expert, cache)  # VD context for B states
        recorded = chunks[rows]  # [N, T, A] -> [B, T, A]
        choices = [recorded]
        for _ in range(PROPOSALS):
            noise = torch.randn_like(recorded)  # [B, T, A]
            proposal = sample(base, context, noise)  # [B, T, A]
            choices.append(proposal.clamp(-1, 1))  # [B, T, A]
        views = cache[-1][1]  # last layer values [B, P, D]
        robot = states[rows]  # [N, A] -> [B, A]
        frozen = critic.target.encode(views, robot)  # [B, S, C]
        scores = [critic.score(frozen, choice) for choice in choices]  # K scores of [B]
        ranked = torch.stack(scores, dim=1)  # [B, K]
        advantages.append(labels(ranked))  # [B, K]
        proposals.append(torch.stack(choices, dim=1))  # [B, K, T, A]
    actions = torch.cat(proposals)  # [N, K, T, A]
    targets = torch.cat(advantages)  # [N, K]
    return actions, targets


def residual_loss(
    base: VDModel, residual: Residual, images: Tensor, actions: Tensor, targets: Tensor, ids: Tensor
) -> dict[str, Tensor]:
    choice = torch.randint(actions.shape[1], (len(ids),), device=ids.device)  # [B]
    chunk = actions[ids, choice]  # [N, K, T, A] -> [B, T, A]
    label = targets[ids, choice]  # [N, K] -> [B]
    jitter = torch.randn_like(label)  # [B]
    perturbation = LABEL_STD * jitter  # [B]
    noisy_label = label + perturbation  # [B]
    noise = torch.randn_like(chunk)  # [B, T, A]
    time = torch.rand(len(ids), device=ids.device)  # [B]
    t = rearrange(time, "batch -> batch 1 1")  # [B, 1, 1]
    x = torch.lerp(noise, chunk, t)  # [B, T, A], broadcast time over T and A
    target = chunk - noise  # [B, T, A]
    with torch.no_grad():
        pixels = images[ids]  # [N, M, 3, H, W] -> [B, M, 3, H, W]
        cache = base.encode_views(pixels)  # per layer, two [B, P, D]
        context = prepare(base.action_expert, cache)  # VD context for B states
        velocity = base.velocity(x, time, context)  # [B, T, A]
    residual_context = prepare(residual, cache)  # trainable projections for B states
    correction = residual(x, time, residual_context, noisy_label)  # [B, T, A]
    predicted = velocity.float()  # [B, T, A]
    guided = predicted + correction  # [B, T, A]
    loss = nn.functional.mse_loss(guided, target)  # scalar
    base_loss = nn.functional.mse_loss(predicted, target)  # scalar, same samples without the residual
    return {"loss": loss, "base_loss": base_loss}


def fit(
    name: str,
    steps: int,
    count: int,
    loss_fn: Callable[[Tensor], dict[str, Tensor]],
    optimizer: torch.optim.Optimizer,
    source: nn.Module,
    target: nn.Module,
) -> None:
    """One optimizer and Polyak update per 256 examples, split to fit the GPU."""
    params = optimizer.param_groups[0]["params"]
    wandb.define_metric(f"{name}/step")
    wandb.define_metric(f"{name}/*", step_metric=f"{name}/step")
    progress = tqdm(range(1, steps + 1), desc=name)
    for step in progress:
        optimizer.zero_grad(set_to_none=True)
        totals: dict[str, Tensor] = {}  # one scalar per metric
        ids = torch.randint(count, (BATCH,), device="cuda")  # [256], sampled with replacement
        for rows in ids.split(MICRO):  # [256] -> groups of [B]
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                metrics = loss_fn(rows)  # scalar means over B examples
                scaled = metrics["loss"] * (len(rows) / BATCH)  # scalar
            scaled.backward()
            for key, value in metrics.items():
                detached = value.detach()  # scalar
                contribution = detached * (len(rows) / BATCH)  # scalar
                totals[key] = totals.get(key, 0.0) + contribution  # scalar
        grad_norm = nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)  # scalar before clipping
        optimizer.step()
        with torch.no_grad():
            for old, new in zip(target.parameters(), source.parameters(), strict=True):
                old.lerp_(new, TAU)  # matching parameter shapes
        totals["grad_norm"] = grad_norm  # scalar
        log = {f"{name}/{key}": value.item() for key, value in totals.items()}  # scalar per key
        wandb.log({**log, f"{name}/step": step, f"{name}/lr": optimizer.param_groups[0]["lr"]})
        if step == 1 or step % 100 == 0 or step == steps:
            progress.set_postfix(loss=log[f"{name}/loss"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="small data subset and one update per model")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    run = json.loads(CONFIG.read_text())
    checkpoint = ROOT / run["output_dir"] / "checkpoints/last/pretrained_model"
    cfg = VDConfig.from_pretrained(checkpoint)
    cfg.compile_model = False
    output = ROOT / "outputs/train" / ("tianji_ag_smoke" if args.smoke else "tianji_ag")
    output.mkdir(parents=True, exist_ok=True)
    root = Path(run["dataset"]["root"])
    critic_steps = 1 if args.smoke else 40_000
    residual_steps = 1 if args.smoke else 5_000
    mode = "offline" if args.smoke else None
    with wandb.init(
        project=run["wandb"]["project"],
        group="tianji_ag",
        dir=output,
        mode=mode if run["wandb"]["enable"] else "disabled",
        config={
            "base": str(checkpoint.resolve()),
            "dataset": root.name,
            "seed": SEED,
            "smoke": args.smoke,
            "batch_size": BATCH,
            "microbatch_size": MICRO,
            "lr": LR,
            "chunk_size": cfg.chunk_size,
            "critic_steps": critic_steps,
            "residual_steps": residual_steps,
            "critic_width": WIDTH,
            "gamma": GAMMA,
            "tau": TAU,
            "expectile": EXPECTILE,
            "bins": BINS,
            "proposals": PROPOSALS,
            "label_std": LABEL_STD,
        },
    ):
        train(checkpoint, cfg, root, output, args.smoke, critic_steps, residual_steps)


def train(
    checkpoint: Path,
    cfg: VDConfig,
    root: Path,
    output: Path,
    smoke: bool,
    critic_steps: int,
    residual_steps: int,
) -> None:
    policy = VDPolicy.from_pretrained(checkpoint, config=cfg)
    policy.requires_grad_(False)
    base = policy.model
    preprocess, _ = make_pre_post_processors(cfg, pretrained_path=checkpoint)
    images, state, chunks, returns, discounts = load_data(root, policy, preprocess, smoke)
    successes = torch.count_nonzero(returns)  # [L] -> scalar
    wandb.summary.update(
        {
            "data/rollout_chunks": len(returns),
            "data/demo_chunks": len(images) - len(returns),
            "data/successes": successes.item(),  # scalar
        }
    )
    std, mean = torch.std_mean(state, dim=0, correction=0)  # [N, A] -> two [A]
    scale = std.clamp_min(1e-6)  # [A]
    centered = state - mean  # [N, A], broadcast across N
    robot = centered / scale  # [N, A], broadcast across N
    labeled = images[: len(returns)]  # [N, M, 3, H, W] -> [L, M, 3, H, W]
    features = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for pixels in tqdm(labeled.split(MICRO), desc="Encoding rollouts"):  # [B, M, 3, H, W]
            cache = base.encode_views(pixels)  # per layer, two [B, P, D]
            features.append(cache[-1][1])  # final values [B, P, D]
    views = torch.cat(features)  # [L, P, D]
    del features, cache
    critic = Critic(cfg).cuda()
    optimizer = torch.optim.Adam(critic.parameters(), lr=LR)
    fit(
        "critic",
        critic_steps,
        len(returns),
        partial(critic.loss, views, robot, chunks, returns, discounts),
        optimizer,
        critic.q,
        critic.target,
    )
    metadata = {"base": str(checkpoint.resolve()), "batch_size": BATCH, "lr": LR, "wandb_id": wandb.run.id}
    torch.save(
        {**metadata, "critic": critic.state_dict(), "mean": mean, "scale": scale}, output / "critic.pt"
    )
    del optimizer, views

    critic.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actions, targets = candidates(base, critic, images, robot, chunks)  # [N, K, T, A], [N, K]
    recorded = targets[:, 0]  # [N, K] -> [N]
    mean_advantage = recorded.mean()  # [N] -> scalar
    wandb.summary["candidates/recorded_advantage"] = mean_advantage.item()  # scalar
    del critic
    residual = Residual(base).cuda()
    ema = copy.deepcopy(residual)
    ema.eval()
    ema.requires_grad_(False)
    optimizer = torch.optim.AdamW(residual.parameters(), lr=LR, weight_decay=1e-4)
    fit(
        "residual",
        residual_steps,
        len(images),
        partial(residual_loss, base, residual, images, actions, targets),
        optimizer,
        residual,
        ema,
    )
    torch.save(
        {**metadata, "residual": residual.state_dict(), "ema": ema.state_dict()}, output / "residual.pt"
    )
    print(f"Saved critic and residual to {output}")


if __name__ == "__main__":
    main()

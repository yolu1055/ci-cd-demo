"""Create CartPole environments and collect visual trajectories."""

from contextlib import closing

import gymnasium as gym
import torch
from torch.nn import functional

from .model import HS


def make_env() -> gym.Env:
    """Create a CartPole environment with RGB rendering.

    Returns:
        A CartPole-v1 environment configured for RGB frame capture.
    """
    return gym.make("CartPole-v1", render_mode="rgb_array")


def image(env: gym.Env) -> torch.Tensor:
    """Convert the current environment frame into a normalized tensor.

    Args:
        env: CartPole environment configured for RGB rendering.

    Returns:
        A floating-point tensor of shape (3, 64, 64)
        with pixel values in the range [0, 1].
    """
    pixels = (
        torch.from_numpy(env.render().copy()).permute(2, 0, 1).float() / 255
    )  # 环境通过 env.render() 输出一张 RGB 图像。
    return functional.interpolate(
        pixels[None], (64, 64), mode="bilinear", align_corners=False
    )[0]


def collect_data(
    num_samples: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect image and action sequences from CartPole.

    Args:
        num_samples: Number of sequences to collect.
        seed: Random seed for environment initialization and actions.

    Returns:
        A pair of tensors containing image sequences of shape
        (num_samples, HS + 1, 3, 64, 64) and actions of shape (num_samples, HS).
    """
    with closing(make_env()) as env:
        return _collect(env, num_samples, seed)


def _collect(
    env: gym.Env,
    num_samples: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect continuous frame and action sequences.

    Args:
        env: Environment used for data collection.
        num_samples: Number of sequences to collect.
        seed: Random seed for reproducible sampling.

    Returns:
        Stacked frame sequences and corresponding actions.
    """
    env.action_space.seed(seed)
    env.reset(seed=seed)
    frames, actions = [image(env)], []
    frame_sequences, action_sequences = [], []
    while len(frame_sequences) < num_samples:
        action = env.action_space.sample()
        terminated, truncated = env.step(action)[2:4]
        actions.append(action)
        frames.append(image(env))
        if len(actions) >= HS:
            frame_sequences.append(torch.stack(frames[-HS - 1 :]))
            action_sequences.append(actions[-HS:])
        if terminated or truncated:
            env.reset()
            frames, actions = [image(env)], []
    return torch.stack(frame_sequences), torch.tensor(
        action_sequences, dtype=torch.long
    )

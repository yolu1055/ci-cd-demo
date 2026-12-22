from contextlib import closing

import gymnasium as gym
import torch
import torch.nn.functional as F

from .model import HS


def make_env():
    return gym.make("CartPole-v1", render_mode="rgb_array")


def image(env):
    x = torch.from_numpy(env.render().copy()).permute(2, 0, 1).float() / 255 #环境通过 env.render() 输出一张 RGB 图像。
    return F.interpolate(x[None], (64, 64), mode='bilinear', align_corners=False)[0]


def collect_data(n, seed):
    with closing(make_env()) as env:
        return _collect(env, n, seed)


def _collect(env, n, seed):
    env.action_space.seed(seed)
    env.reset(seed=seed)
    frames, actions = [image(env)], []
    xs, aa = [], []
    while len(xs) < n:
        a = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(a)
        actions.append(a)
        frames.append(image(env))
        if len(actions) >= HS:
            xs.append(torch.stack(frames[-HS-1:]))
            aa.append(actions[-HS:])
        if terminated or truncated:
            env.reset()
            frames, actions = [image(env)], []
    return torch.stack(xs), torch.tensor(aa, dtype=torch.long)

from contextlib import closing
from itertools import product

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .environment import image, make_env
from .model import HS


class SIGReg(nn.Module):
    # Random projections and empirical characteristic function matching.
    def __init__(self, knots=17, num_proj=128):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots)
        dt = 3 / (knots - 1)
        w = torch.full_like(t, 2 * dt)
        w[[0, -1]] = dt
        phi = torch.exp(-t.square() / 2)
        self.register_buffer('t', t)
        self.register_buffer('phi', phi)
        self.register_buffer('weights', w * phi)

    def forward(self, z):
        # z: [T, B, D]; estimate the distribution across the batch.
        a = F.normalize(torch.randn(z.size(-1), self.num_proj, device=z.device), dim=0)
        x = (z @ a).unsqueeze(-1) * self.t
        err = (x.cos().mean(1) - self.phi).square() + x.sin().mean(1).square()
        return (err @ self.weights).mean() * z.size(1)


def train(model, data, epochs):
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    reg = SIGReg()
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for idx in torch.randperm(len(data[0])).split(16):
            if len(idx) < 2:
                continue
            info = model.encode({'pixels': data[0][idx], 'action': data[1][idx]})
            z = info['emb']
            pred = model.predict(z[:, :-1], info['act_emb'])
            pred_loss = F.mse_loss(pred, z[:, 1:])
            sigreg_loss = reg(z.transpose(0, 1))
            loss = pred_loss + .09 * sigreg_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        print(f'Epoch {epoch+1}: Loss={history[-1]:.6f}')
    return history

@torch.no_grad()
def test_prediction(model, data):
    model.eval()
    info = model.encode({'pixels': data[0], 'action': data[1]})
    pred = model.predict(info['emb'][:, :-1], info['act_emb'])
    print('Test MSE:', F.mse_loss(pred, info['emb'][:, 1:]).item())



@torch.no_grad()
def planning(model, horizon=5):
    """Choose the first action of the lowest-cost sequence at each step."""
    model.eval()
    with closing(make_env()) as env:
        env.reset(seed=123)
        with closing(make_env()) as goal_env:
            goal_env.reset(seed=0)
            goal_env.unwrapped.state = np.zeros(4, dtype=np.float64)
            goal = model.encode({"pixels": image(goal_env)[None, None]})["emb"][:, -1]
        return _rollout(model, env, goal, horizon)


def _rollout(model, env, goal, horizon):
    frames, actions = [image(env)], []
    candidates = torch.tensor(list(product([0, 1], repeat=horizon)), dtype=torch.long)
    reward_sum = 0
    for _ in range(500):
        if len(frames) < HS:
            action = int(env.action_space.sample())
        else:
            cost = model.get_cost(torch.stack(frames[-HS:])[None], torch.tensor(actions[-HS+1:], dtype=torch.long), candidates, goal)
            action = int(candidates[cost.argmin(), 0])
        _, reward, terminated, truncated, _ = env.step(action)
        reward_sum += reward
        frames.append(image(env))
        actions.append(action)
        if terminated or truncated:
            break
    print("Total reward:", reward_sum)
    return reward_sum

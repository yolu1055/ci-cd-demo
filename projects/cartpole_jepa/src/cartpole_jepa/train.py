"""Define visual encoders and action-conditioned JEPA predictors."""

from contextlib import closing
from itertools import product

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional

from .environment import image, make_env
from .model import HS, JEPA


class SIGReg(nn.Module):
    """Regularize latent features using random projections."""

    # Random projections and empirical characteristic function matching.
    def __init__(
        self,
        knots: int = 17,
        num_proj: int = 128,
    ) -> None:
        super().__init__()
        self.num_proj = num_proj
        grid_points = torch.linspace(0, 3, knots)
        step_size = 3 / (knots - 1)
        weights = torch.full_like(grid_points, 2 * step_size)
        weights[[0, -1]] = step_size
        phi = torch.exp(-grid_points.square() / 2)
        self.register_buffer("t", grid_points)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Compute the regularization loss for latent features.

        Args:
            embeddings: Latent features of shape (time_steps, batch_size, embed_dim).

        Returns:
            A scalar regularization loss.
        """
        # z: [T, B, D]; estimate the distribution across the batch.
        projections = functional.normalize(
            torch.randn(embeddings.size(-1), self.num_proj, device=embeddings.device),
            dim=0,
        )
        projected_features = (embeddings @ projections).unsqueeze(-1) * self.t
        err = (
            projected_features.cos().mean(1) - self.phi
        ).square() + projected_features.sin().mean(1).square()
        return (err @ self.weights).mean() * embeddings.size(1)


def train(
    model: JEPA,
    data: tuple[torch.Tensor, torch.Tensor],
    epochs: int,
) -> list[float]:
    """Train the JEPA model on collected CartPole sequences.

    Args:
        model: JEPA model to train.
        data: Image sequences and corresponding actions.
        epochs: Number of training epochs.

    Returns:
        Mean training loss for each epoch.
    """
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    reg = SIGReg()
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for idx in torch.randperm(len(data[0])).split(16):
            if len(idx) < 2:
                continue
            info = model.encode({"pixels": data[0][idx], "action": data[1][idx]})
            embeddings = info["emb"]
            pred = model.predict(embeddings[:, :-1], info["act_emb"])
            pred_loss = functional.mse_loss(pred, embeddings[:, 1:])
            sigreg_loss = reg(embeddings.transpose(0, 1))
            loss = pred_loss + 0.09 * sigreg_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        print(f"Epoch {epoch + 1}: Loss={history[-1]:.6f}")
    return history


@torch.no_grad()
def test_prediction(
    model: JEPA,
    data: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Evaluate and print the mean squared prediction error.

    Args:
        model: JEPA model to evaluate.
        data: Image sequences and corresponding actions.
    """
    model.eval()
    info = model.encode({"pixels": data[0], "action": data[1]})
    pred = model.predict(info["emb"][:, :-1], info["act_emb"])
    print("Test MSE:", functional.mse_loss(pred, info["emb"][:, 1:]).item())


@torch.no_grad()
def planning(
    model: JEPA,
    horizon: int = 5,
) -> float:
    """Plan actions by minimizing the predicted distance to a goal.

    Args:
        model: Trained JEPA model.
        horizon: Number of future actions in each candidate sequence.

    Returns:
        Total reward accumulated during the planning episode.
    """
    model.eval()
    with closing(make_env()) as env:
        env.reset(seed=123)
        with closing(make_env()) as goal_env:
            goal_env.reset(seed=0)
            goal_env.unwrapped.state = np.zeros(4, dtype=np.float64)
            goal = model.encode({"pixels": image(goal_env)[None, None]})["emb"][:, -1]
        return _rollout(model, env, goal, horizon)


def _rollout(
    model: JEPA,
    env: gym.Env,
    goal: torch.Tensor,
    horizon: int,
) -> float:
    """Execute a planning episode using candidate action sequences.

    Args:
        model: Trained JEPA model for predicting future embeddings.
        env: CartPole environment used for evaluation.
        goal: Target visual embedding for planning.
        horizon: Number of future actions in each candidate sequence.

    Returns:
        Total reward accumulated during the episode.
    """

    frames, actions = [image(env)], []
    candidates = torch.tensor(list(product([0, 1], repeat=horizon)), dtype=torch.long)
    reward_sum = 0
    for step_index in range(500):
        if len(frames) < HS:
            action = int(env.action_space.sample())
        else:
            cost = model.get_cost(
                torch.stack(frames[-HS:])[None],
                torch.tensor(actions[-HS + 1 :], dtype=torch.long),
                candidates,
                goal,
            )
            action = int(candidates[cost.argmin(), 0])
        reward, terminated, truncated = env.step(action)[1:4]
        reward_sum += reward
        frames.append(image(env))
        actions.append(action)
        if terminated or truncated:
            break
    print("Total reward:", reward_sum)
    return reward_sum

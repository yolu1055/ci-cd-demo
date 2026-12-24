"""Visualize training losses for CartPole JEPA experiments."""

from collections.abc import Sequence
from pathlib import Path
from typing import Union

import matplotlib.pyplot as plt


def plot_loss(
    history: Sequence[float],
    path: Union[str, Path] = "jepa_cartpole_visual_loss.png",
) -> None:
    """Save the training loss curve.

    Args:
        history: Mean training loss for each epoch.
        path: Destination path for the loss figure.
    """
    fig, axes = plt.subplots()
    try:
        axes.plot(range(1, len(history) + 1), history)
        axes.set(xlabel="Epoch", ylabel="Loss")
        axes.grid(True)
        fig.savefig(path)
    finally:
        plt.close(fig)

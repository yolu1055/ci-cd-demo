"""Run the visual CartPole experiment."""

import argparse
from dataclasses import dataclass

import torch

from cartpole_jepa.environment import collect_data
from cartpole_jepa.model import JEPA
from cartpole_jepa.train import planning, test_prediction, train
from cartpole_jepa.visualization import plot_loss


@dataclass
class Config:
    samples: int = 512
    epochs: int = 3
    seed: int = 42
    debug: bool = False


def main(config=None):
    if config is None:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--debug", action="store_true",
                            help="Train on 16 samples for one epoch and skip planning and files.")
        config = Config(debug=parser.parse_args().debug)

    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    model = JEPA()
    data = collect_data(16 if config.debug else config.samples, config.seed)
    history = train(model, data, 1 if config.debug else config.epochs)
    test_prediction(model, collect_data(16, 123))
    if not config.debug:
        torch.save(model.state_dict(), "jepa_cartpole_visual.pth")
        planning(model)
        plot_loss(history)


if __name__ == "__main__":
    main()

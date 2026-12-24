import math
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from cartpole_jepa import train as training
from cartpole_jepa.model import JEPA
from cartpole_jepa.train import train


def test_training_step() -> None:
    torch.manual_seed(42)
    model = JEPA()
    before = model.pred_proj.weight.detach().clone()
    data = torch.rand(2, 4, 3, 64, 64), torch.zeros(2, 3, dtype=torch.long)
    losses = train(model, data, 1)
    assert len(losses) == 1 and math.isfinite(losses[0])
    assert not torch.equal(before, model.pred_proj.weight)


def test_sigreg_zero_features() -> None:
    regularizer = training.SIGReg()
    features = torch.zeros(3, 2, 64, requires_grad=True)
    loss = regularizer(features)
    expected = 2 * ((1 - regularizer.phi).square() * regularizer.weights).sum()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(features.grad).all()


def test_skip_singleton_tail() -> None:
    model = JEPA()
    data = torch.rand(17, 4, 3, 64, 64), torch.zeros(17, 3, dtype=torch.long)
    batches = []
    model.encoder.register_forward_hook(
        lambda module, inputs, output: batches.append(len(inputs[0]))
    )
    history = train(model, data, 1)
    assert batches == [16 * 4]
    assert math.isfinite(history[0])


def test_prediction_mse(
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = Mock()
    model.encode.return_value = {
        "emb": torch.tensor([[[0.0], [2.0], [4.0]]]),
        "act_emb": None,
    }
    model.predict.return_value = torch.tensor([[[1.0], [1.0]]])
    training.test_prediction(model, (None, None))
    assert capsys.readouterr().out.strip() == "Test MSE: 5.0"


def test_planning_chooses_first_action_of_cheapest_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, goal = Mock(), Mock()
    env.action_space.sample.side_effect = [0, 1]
    env.step.side_effect = [(None, 1, False, index == 2, {}) for index in range(3)]
    env.render.return_value = goal.render.return_value = np.zeros(
        (8, 8, 3), dtype=np.uint8
    )
    monkeypatch.setattr(training, "make_env", Mock(side_effect=[env, goal]))
    model = JEPA()
    costs = Mock(return_value=torch.tensor([3.0, 4.0, 0.0, 1.0]))
    monkeypatch.setattr(model, "get_cost", costs)
    assert training.planning(model, horizon=2) == 3
    assert costs.call_args.args[2].tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert env.step.call_args_list == [call(0), call(1), call(1)]
    env.close.assert_called_once()
    goal.close.assert_called_once()

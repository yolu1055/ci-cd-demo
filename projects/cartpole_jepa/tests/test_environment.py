from unittest.mock import Mock

import numpy as np
import pytest
import torch
from cartpole_jepa import environment
from cartpole_jepa.environment import collect_data


def test_frame_windows() -> None:
    frames, actions = collect_data(2, 42)
    assert frames.shape == (2, 4, 3, 64, 64)
    assert actions.shape == (2, 3)
    assert torch.equal(frames[0, 1:], frames[1, :-1])
    assert 0 <= frames.min() <= frames.max() <= 1


def test_windows_restart_after_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = Mock()
    env.action_space.sample.side_effect = [0, 0, 0, 1, 1, 1]
    env.step.side_effect = [(None, 1, index == 2, False, {}) for index in range(6)]
    env.render.side_effect = [
        np.full((4, 4, 3), value, dtype=np.uint8) for value in range(8)
    ]
    monkeypatch.setattr(environment, "make_env", lambda: env)
    frames, actions = collect_data(2, 42)
    assert actions.tolist() == [[0, 0, 0], [1, 1, 1]]
    torch.testing.assert_close(
        frames[:, :, 0, 0, 0], torch.arange(8).reshape(2, 4) / 255
    )
    assert env.reset.call_count == 2
    env.close.assert_called_once()

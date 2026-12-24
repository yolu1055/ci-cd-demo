import runpy
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from cartpole_jepa import main as app


@pytest.fixture(autouse=True)
def restore_torch_state() -> Iterator[None]:
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


def test_debug_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["cartpole-jepa", "--debug"])
    runpy.run_path(app.__file__, run_name="__main__")
    output = capsys.readouterr().out
    assert output.count("Epoch ") == 1
    assert "Test MSE:" in output
    assert not list(tmp_path.iterdir())


def test_normal_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    planner = Mock()
    monkeypatch.setattr(app, "planning", planner)
    app.main(app.Config(samples=2, epochs=1, seed=7))
    planner.assert_called_once()
    model = planner.call_args.args[0]
    saved = torch.load(tmp_path / "jepa_cartpole_visual.pth", weights_only=True)
    torch.testing.assert_close(saved, model.state_dict())
    assert (tmp_path / "jepa_cartpole_visual_loss.png").stat().st_size > 0

from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from cartpole_jepa.visualization import plot_loss


def test_save_curve(tmp_path: Path) -> None:
    figures = plt.get_fignums()
    path = tmp_path / "curve.png"
    plot_loss([1.0, 0.5, 0.25], path)
    assert plt.imread(path).size > 0
    assert plt.get_fignums() == figures


def test_close_figure_on_save_error(tmp_path: Path) -> None:
    figures = plt.get_fignums()
    with pytest.raises(FileNotFoundError):
        plot_loss([1.0], tmp_path / "missing" / "curve.png")
    assert plt.get_fignums() == figures

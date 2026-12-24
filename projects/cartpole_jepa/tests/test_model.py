import torch
from cartpole_jepa.model import JEPA


def test_candidate_costs() -> None:
    model = JEPA().eval()
    candidates = torch.tensor([[0, 1], [1, 0]])
    costs = model.get_cost(
        torch.zeros(1, 3, 3, 64, 64),
        torch.tensor([0, 1]),
        candidates,
        torch.zeros(1, 64),
    )
    assert costs.shape == (2,)
    assert torch.isfinite(costs).all()


@torch.no_grad()
def test_encode_and_predict() -> None:
    model = JEPA().eval()
    info = model.encode(
        {
            "pixels": torch.rand(2, 4, 3, 64, 64),
            "action": torch.tensor([[0, 1, 0], [1, 0, 1]]),
        }
    )
    assert info["emb"].shape == (2, 4, 64)
    assert info["act_emb"].shape == (2, 3, 64)
    prediction = model.predict(info["emb"][:, :-1], info["act_emb"])
    assert prediction.shape == (2, 3, 64)
    assert torch.isfinite(prediction).all()


@torch.no_grad()
def test_rollout_preserves_history_and_shared_prefix() -> None:
    model = JEPA().eval()
    history = torch.randn(1, 3, 64)
    candidates = torch.tensor([[0, 0], [0, 1]])
    result = model.rollout(history, torch.tensor([1, 0]), candidates)
    assert result.shape == (2, 5, 64)
    torch.testing.assert_close(result[:, :3], history.expand(2, -1, -1))
    torch.testing.assert_close(result[0, 3], result[1, 3])


def test_cost_uses_final_state_squared_distance() -> None:
    states = torch.tensor([[[9.0, 9.0], [4.0, 6.0]], [[0.0, 0.0], [1.0, 2.0]]])
    costs = JEPA().criterion(states, torch.tensor([[1.0, 2.0]]))
    torch.testing.assert_close(costs, torch.tensor([25.0, 0.0]))

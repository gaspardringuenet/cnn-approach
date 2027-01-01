import pytest
import torch

from cnn_approach.rfcm import RFCMLoss


@pytest.mark.parametrize("mode", ["global", "patch"])
def test_rfcm_centers_directed_neighbors_and_gradients(mode):
    memberships = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]], requires_grad=True)
    target = torch.tensor([[[[0.0, 2.0]], [[0.0, 0.0]]]])
    valid = torch.tensor([[[True, True]]])
    initial = torch.tensor([[0.0, 0.0], [2.0, 0.0]]) if mode == "global" else None
    loss = RFCMLoss(2, mode, spatial_weight=3, initial_centers=initial)
    result = loss(memberships, target, valid)
    torch.testing.assert_close(
        result.centers[0], torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    )
    assert result.pixels == 2 and result.pairs == 2
    assert result.distance_sum.item() == 0
    assert result.spatial_sum.item() == 2
    assert result.loss.item() == 3
    result.loss.backward()
    assert memberships.grad is not None and torch.isfinite(memberships.grad).all()
    if mode == "global":
        grad: torch.Tensor | None = loss.centers.grad
        assert grad is not None and torch.isfinite(grad).all()


def test_rfcm_ignores_invalid_values_and_handles_no_pairs_and_empty_centers():
    memberships = torch.tensor([[[[1.0, 1.0]], [[0.0, 0.0]]]], requires_grad=True)
    target = torch.tensor([[[[3.0, float("nan")]], [[4.0, float("inf")]]]])
    valid = torch.tensor([[[True, False]]])
    result = RFCMLoss(2, "patch")(memberships, target, valid)
    assert result.pixels == 1 and result.pairs == 0
    assert result.center_mass[0, 1] == 0
    assert result.loss.item() == 0
    result.loss.backward()
    assert memberships.grad is not None and torch.isfinite(memberships.grad).all()
    with pytest.raises(ValueError, match="valid pixels"):
        RFCMLoss(2, "patch")(memberships, target, torch.zeros_like(valid))


def test_rfcm_patch_centers_are_per_patch_and_neighbor_weights_apply():
    membership = [[[[1.0], [0.0]], [[0.0], [1.0]]]]
    memberships = torch.tensor(membership * 2)
    target = torch.tensor(
        [
            [[[0.0], [2.0]], [[0.0], [0.0]]],
            [[[100.0], [102.0]], [[0.0], [0.0]]],
        ]
    )
    valid = torch.ones(2, 2, 1, dtype=torch.bool)
    objective = RFCMLoss(2, "patch", neighbor_weights=(3, 5, 7))
    result = objective(memberships, target, valid)
    torch.testing.assert_close(
        result.centers[:, :, 0], torch.tensor([[0.0, 2.0], [100.0, 102.0]])
    )
    assert result.pairs == 4
    assert result.spatial_sum.item() == 12
    assert result.loss.item() == 3

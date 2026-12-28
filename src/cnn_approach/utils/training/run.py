import time

import torch
from torch.utils.data import DataLoader

from ...model import MembershipNet
from ...rfcm import RFCMLoss
from .metrics import Metrics


def run_epoch(
    model: MembershipNet,
    objective: RFCMLoss,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> dict:
    """Run one pass over ``loader``, training when an optimizer is given.

    Parameters
    ----------
    model : MembershipNet
        Produces per-pixel cluster memberships of shape ``(N, K, H, W)``.
        Used in train mode when ``optimizer`` is given, eval mode otherwise.
    objective : RFCMLoss
        Masked RFCM objective; supplies the cluster count, the spatial weight
        and, in global mode, the shared centers.
    loader : DataLoader
        Yields dicts from ``PatchDataset`` with ``input`` ``(N, 3, H, W)``,
        ``target`` ``(N, 2, H, W)`` and boolean ``valid`` ``(N, H, W)`` tensors.
    device : torch.device
        Device the batches are moved to.
    optimizer : torch.optim.Optimizer or None
        When given, gradients are computed and parameters are updated. When
        None, the pass runs without gradients, as for validation.

    Returns
    -------
    dict
        Epoch metrics:

        - ``loss``: mean distance plus ``spatial_weight`` times mean spatial term.
        - ``distance``: mean squared distance per valid pixel, in dB squared.
        - ``spatial``: mean cross-cluster term per valid directed neighbour pair.
        - ``valid_pixels``, ``valid_directed_pairs``: counts over the epoch.
        - ``skipped_empty_patches``: patches without any valid pixel.
        - ``membership_usage``: mean membership of each cluster over valid pixels.
        - ``mean_entropy``: mean membership entropy per valid pixel, in nats.
        - ``near_empty_centers``: (batch, cluster) pairs whose center mass is
          below 1e-8. A cluster can be counted once per batch.
        - ``min_center_separation_db``: smallest distance between two centers in
          any batch. In patch mode centers are per patch, so this measures
          separation within a patch.
        - ``seconds``, ``valid_pixels_per_second``: wall-clock timing.
        - ``mps_allocated_bytes``: only on MPS devices.

    Raises
    ------
    RuntimeError
        If the loss, a gradient, or a parameter becomes non-finite.
    ValueError
        If the loader yields no valid pixels.
    """
    started = time.perf_counter()
    if optimizer is None:
        totals = _validation_pass(model, objective, loader, device)
    else:
        totals = _training_pass(model, objective, loader, device, optimizer)
    if not totals.valid_pixels:
        raise ValueError("split contains no valid patches")
    seconds = time.perf_counter() - started
    return totals.to_record(objective.spatial_weight, seconds, device)


def _training_pass(
    model: MembershipNet,
    objective: RFCMLoss,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
) -> Metrics:
    model.train()
    totals = Metrics.empty(objective.clusters)
    for batch in loader:
        # Patches with no valid pixel have nothing to score; drop them.
        keep = batch["valid"].flatten(1).any(dim=1)
        totals.skipped_empty_patches += int((~keep).sum().item())
        if not keep.any():
            continue
        inputs = batch["input"][keep].to(device)
        target = batch["target"][keep].to(device)
        valid = batch["valid"][keep].to(device)

        optimizer.zero_grad(set_to_none=True)
        membership = model(inputs)
        result = objective(membership, target, valid)
        _check_loss_finite(result.loss)
        result.loss.backward()
        _check_grads_finite(model, objective)
        optimizer.step()
        _check_params_finite(model, objective)
        # Read after the step: global centers are a live view of the parameter.
        totals += Metrics.from_batch(membership, valid, result)
    return totals


def _validation_pass(
    model: MembershipNet,
    objective: RFCMLoss,
    loader: DataLoader,
    device: torch.device,
) -> Metrics:
    model.eval()
    totals = Metrics.empty(objective.clusters)
    with torch.no_grad():
        for batch in loader:
            keep = batch["valid"].flatten(1).any(dim=1)
            totals.skipped_empty_patches += int((~keep).sum().item())
            if not keep.any():
                continue
            inputs = batch["input"][keep].to(device)
            target = batch["target"][keep].to(device)
            valid = batch["valid"][keep].to(device)

            membership = model(inputs)
            result = objective(membership, target, valid)
            _check_loss_finite(result.loss)
            totals += Metrics.from_batch(membership, valid, result)
    return totals


def _check_loss_finite(loss: torch.Tensor) -> None:
    if not torch.isfinite(loss):
        raise RuntimeError("RFCM loss became non-finite")


def _check_grads_finite(model: MembershipNet, objective: RFCMLoss) -> None:
    """Check gradients before the step so a bad update is never applied."""
    for parameter in (*model.parameters(), *objective.parameters()):
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise RuntimeError("RFCM gradients became non-finite")


def _check_params_finite(model: MembershipNet, objective: RFCMLoss) -> None:
    for parameter in (*model.parameters(), *objective.parameters()):
        if not torch.isfinite(parameter).all():
            raise RuntimeError("model or prototype parameters became non-finite")

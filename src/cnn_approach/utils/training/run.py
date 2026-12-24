import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ...model import MembershipNet
from ...rfcm import RFCMLoss, RFCMResult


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
    model.train(optimizer is not None)
    distance, spatial, entropy = 0.0, 0.0, 0.0
    pixels, pairs, skipped, empty_centers = 0, 0, 0, 0
    usage = np.zeros(objective.clusters, dtype=np.float64)
    separation = math.inf
    started = time.perf_counter()
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            # Patches with no valid pixel have nothing to score; drop them.
            keep = batch["valid"].flatten(1).any(dim=1)
            skipped += int((~keep).sum().item())
            if not keep.any():
                continue
            inputs = batch["input"][keep].to(device)
            target = batch["target"][keep].to(device)
            valid = batch["valid"][keep].to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            membership = model(inputs)
            result: RFCMResult = objective(membership, target, valid)
            if not torch.isfinite(result.loss):
                raise RuntimeError("RFCM loss became non-finite")
            if optimizer is not None:
                result.loss.backward()
                # Check gradients before the step so a bad update is never applied.
                for parameter in (*model.parameters(), *objective.parameters()):
                    if (
                        parameter.grad is not None
                        and not torch.isfinite(parameter.grad).all()
                    ):
                        raise RuntimeError("RFCM gradients became non-finite")
                optimizer.step()
                for parameter in (*model.parameters(), *objective.parameters()):
                    if not torch.isfinite(parameter).all():
                        raise RuntimeError(
                            "model or prototype parameters became non-finite"
                        )

            distance += float(result.distance_sum.detach().cpu())
            spatial += float(result.spatial_sum.detach().cpu())
            pixels += result.pixels
            pairs += result.pairs
            # Invalid pixels are zeroed so they add nothing to usage or entropy.
            masked = membership.detach() * valid[:, None]
            usage += masked.sum(dim=(0, 2, 3)).cpu().numpy()
            entropy += float(
                (-(masked * membership.detach().clamp_min(1e-12).log()).sum()).cpu()
            )
            empty_centers += int((result.center_mass.detach() < 1e-8).sum().item())
            centers = result.centers.detach().cpu().numpy()
            distances = np.linalg.norm(
                centers[:, :, None] - centers[:, None, :], axis=-1
            )
            # Exclude each center's zero distance to itself from the minimum.
            diagonal = np.arange(objective.clusters)
            distances[:, diagonal, diagonal] = np.inf
            separation = min(separation, float(distances.min()))
    if not pixels:
        raise ValueError("split contains no valid patches")
    seconds = time.perf_counter() - started
    distance_mean = distance / pixels
    spatial_mean = spatial / pairs if pairs else 0.0
    metrics = {
        "loss": distance_mean + objective.spatial_weight * spatial_mean,
        "distance": distance_mean,
        "spatial": spatial_mean,
        "valid_pixels": pixels,
        "valid_directed_pairs": pairs,
        "skipped_empty_patches": skipped,
        "membership_usage": (usage / pixels).tolist(),
        "mean_entropy": entropy / pixels,
        "near_empty_centers": empty_centers,
        "min_center_separation_db": separation,
        "seconds": seconds,
        "valid_pixels_per_second": pixels / seconds,
    }
    # Only MPS memory use is recorded; other devices omit the key.
    if device.type == "mps":
        metrics["mps_allocated_bytes"] = torch.mps.current_allocated_memory()
    return metrics

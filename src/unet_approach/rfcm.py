"""Masked RFCM with global or differentiable per-patch centers."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn


@dataclass
class RFCMResult:
    loss: torch.Tensor
    distance_sum: torch.Tensor
    spatial_sum: torch.Tensor
    pixels: int
    pairs: int
    centers: torch.Tensor
    center_mass: torch.Tensor


class RFCMLoss(nn.Module):
    def __init__(
        self,
        clusters: int,
        center_mode: Literal["global", "patch"],
        fuzzifier: float = 2,
        spatial_weight: float = 1,
        neighbor_weights: tuple[float, float, float] = (1, 1, 1),
        initial_centers: torch.Tensor | None = None,
    ):
        super().__init__()
        if clusters < 2 or center_mode not in ("global", "patch"):
            raise ValueError(
                "at least two clusters and a valid center mode are required"
            )
        if not math.isfinite(fuzzifier) or fuzzifier <= 1:
            raise ValueError("fuzzifier must be finite and greater than 1")
        if not math.isfinite(spatial_weight) or spatial_weight < 0:
            raise ValueError("spatial weight must be finite and nonnegative")
        if len(neighbor_weights) != 3 or any(
            not math.isfinite(x) or x < 0 for x in neighbor_weights
        ):
            raise ValueError(
                "neighbor weights must be three finite nonnegative numbers"
            )
        self.clusters = clusters
        self.center_mode = center_mode
        self.fuzzifier = fuzzifier
        self.spatial_weight = spatial_weight
        self.neighbor_weights = neighbor_weights
        if center_mode == "global":
            if initial_centers is None or initial_centers.shape != (clusters, 2):
                raise ValueError(
                    "global centers require K initial two-dimensional responses"
                )
            if not torch.isfinite(initial_centers).all():
                raise ValueError("initial centers must be finite")
            self.centers = nn.Parameter(initial_centers.detach().clone())
        else:
            self.register_parameter("centers", None)

    def forward(
        self, membership: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
    ) -> RFCMResult:
        if (
            membership.ndim != 4
            or membership.shape[1] != self.clusters
            or target.shape != (membership.shape[0], 2, *membership.shape[2:])
            or valid.shape != (membership.shape[0], *membership.shape[2:])
            or valid.dtype != torch.bool
        ):
            raise ValueError(
                "membership, target, or validity mask has an invalid shape or dtype"
            )
        pixels = int(valid.sum().item())
        if not pixels or not valid.flatten(1).any(dim=1).all():
            raise ValueError("each patch in an RFCM batch must contain valid pixels")
        if (
            not torch.isfinite(membership).all()
            or not torch.isfinite(target.movedim(1, -1)[valid]).all()
        ):
            raise ValueError("memberships and valid targets must be finite")
        safe_target = torch.where(valid[:, None], target, 0)
        fuzzy = membership.pow(self.fuzzifier) * valid[:, None]
        mass = fuzzy.sum(dim=(2, 3))
        if self.centers is None:
            numerator = torch.einsum("bkhw,bchw->bkc", fuzzy, safe_target)
            centers = numerator / mass.clamp_min(1e-8)[..., None]
        else:
            centers = self.centers.unsqueeze(0).expand(membership.shape[0], -1, -1)
        difference = safe_target[:, None] - centers[..., None, None]
        distance_sum = (fuzzy * difference.square().sum(dim=2)).sum()

        spatial_sum = membership.sum() * 0
        pairs = 0
        height, width = membership.shape[2:]
        for dp in (-1, 0, 1):
            for dd in (-1, 0, 1):
                if (dp == 0 and dd == 0) or abs(dp) >= height or abs(dd) >= width:
                    continue
                p0, p1 = (
                    slice(max(0, -dp), min(height, height - dp)),
                    slice(max(0, dp), min(height, height + dp)),
                )
                d0, d1 = (
                    slice(max(0, -dd), min(width, width - dd)),
                    slice(max(0, dd), min(width, width + dd)),
                )
                pair_mask = valid[:, p0, d0] & valid[:, p1, d1]
                pairs += int(pair_mask.sum().item())
                first, second = fuzzy[:, :, p0, d0], fuzzy[:, :, p1, d1]
                cross_cluster = (
                    first * (second.sum(dim=1, keepdim=True) - second)
                ).sum(dim=1)
                weight = self.neighbor_weights[2 if dp and dd else 0 if dp else 1]
                spatial_sum = spatial_sum + weight * (cross_cluster * pair_mask).sum()
        spatial = spatial_sum / pairs if pairs else spatial_sum
        return RFCMResult(
            loss=distance_sum / pixels + self.spatial_weight * spatial,
            distance_sum=distance_sum,
            spatial_sum=spatial_sum,
            pixels=pixels,
            pairs=pairs,
            centers=centers,
            center_mass=mass,
        )

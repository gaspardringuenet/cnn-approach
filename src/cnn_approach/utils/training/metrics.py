import math
from dataclasses import dataclass
from typing import Self

import numpy as np
import torch

from ...rfcm import RFCMResult


@dataclass
class Metrics:
    """Additive totals for a batch or an epoch; ``+`` merges two of them."""

    usage_sum: np.ndarray  # per-cluster membership summed over valid pixels
    distance_sum: float = 0.0  # squared dB distances summed over valid pixels
    spatial_sum: float = 0.0  # cross-cluster terms summed over valid directed pairs
    entropy_sum: float = 0.0  # membership entropy in nats summed over valid pixels
    valid_pixels: int = 0
    valid_directed_pairs: int = 0
    skipped_empty_patches: int = 0
    near_empty_centers: int = 0
    min_center_separation_db: float = math.inf

    @classmethod
    def empty(cls, clusters: int) -> Self:
        return cls(usage_sum=np.zeros(clusters, dtype=np.float64))

    @classmethod
    def from_batch(
        cls,
        membership: torch.Tensor,
        valid: torch.Tensor,
        result: RFCMResult,
    ) -> Self:
        membership = membership.detach()
        # Invalid pixels are zeroed so they add nothing to usage or entropy.
        masked = membership * valid[:, None]
        return cls(
            usage_sum=masked.sum(dim=(0, 2, 3)).cpu().numpy(),
            distance_sum=float(result.distance_sum.detach().cpu()),
            spatial_sum=float(result.spatial_sum.detach().cpu()),
            entropy_sum=float(
                (-(masked * membership.clamp_min(1e-12).log()).sum()).cpu()
            ),
            valid_pixels=result.pixels,
            valid_directed_pairs=result.pairs,
            near_empty_centers=int((result.center_mass.detach() < 1e-8).sum().item()),
            min_center_separation_db=_min_center_separation(
                result.centers.detach().cpu().numpy()
            ),
        )

    def __add__(self, other: Self) -> Self:
        return type(self)(
            usage_sum=self.usage_sum + other.usage_sum,
            distance_sum=self.distance_sum + other.distance_sum,
            spatial_sum=self.spatial_sum + other.spatial_sum,
            entropy_sum=self.entropy_sum + other.entropy_sum,
            valid_pixels=self.valid_pixels + other.valid_pixels,
            valid_directed_pairs=self.valid_directed_pairs + other.valid_directed_pairs,
            skipped_empty_patches=self.skipped_empty_patches
            + other.skipped_empty_patches,
            near_empty_centers=self.near_empty_centers + other.near_empty_centers,
            min_center_separation_db=min(
                self.min_center_separation_db, other.min_center_separation_db
            ),
        )

    def to_record(
        self, spatial_weight: float, seconds: float, device: torch.device
    ) -> dict:
        distance = self.distance_sum / self.valid_pixels
        spatial = (
            self.spatial_sum / self.valid_directed_pairs
            if self.valid_directed_pairs
            else 0.0
        )
        record = {
            "loss": distance + spatial_weight * spatial,
            "distance": distance,
            "spatial": spatial,
            "valid_pixels": self.valid_pixels,
            "valid_directed_pairs": self.valid_directed_pairs,
            "skipped_empty_patches": self.skipped_empty_patches,
            "membership_usage": (self.usage_sum / self.valid_pixels).tolist(),
            "mean_entropy": self.entropy_sum / self.valid_pixels,
            "near_empty_centers": self.near_empty_centers,
            "min_center_separation_db": self.min_center_separation_db,
            "seconds": seconds,
            "valid_pixels_per_second": self.valid_pixels / seconds,
        }
        # Only MPS memory use is recorded; other devices omit the key.
        if device.type == "mps":
            record["mps_allocated_bytes"] = torch.mps.current_allocated_memory()
        return record


def _min_center_separation(centers: np.ndarray) -> float:
    """Smallest distance between two centers, over a ``(batch, clusters, 2)`` array."""
    distances = np.linalg.norm(centers[:, :, None] - centers[:, None, :], axis=-1)
    # Exclude each center's zero distance to itself from the minimum.
    diagonal = np.arange(centers.shape[1])
    distances[:, diagonal, diagonal] = np.inf
    return float(distances.min())

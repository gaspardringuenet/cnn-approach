"""Dataset class and utilities to split, validate and normalize acoustic data."""

from .dataset import Normalization, PatchDataset, PatchDatasetError, fit_normalization
from .split import split_at_time_gaps, split_chronologically, validate_splits
from .validate import resolve_channel_indices, validate_input

__all__ = [
    "Normalization",
    "PatchDataset",
    "PatchDatasetError",
    "fit_normalization",
    "resolve_channel_indices",
    "split_at_time_gaps",
    "split_chronologically",
    "validate_input",
    "validate_splits",
]

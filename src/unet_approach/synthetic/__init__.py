"""Synthetic acoustic-scene generation."""

from .build import SyntheticConfig, _apply_shape, _boundary_weights, generate_synthetic, main

__all__ = ["SyntheticConfig", "generate_synthetic", "main", "_apply_shape", "_boundary_weights"]

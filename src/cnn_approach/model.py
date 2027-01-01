"""CluNet-inspired membership network."""

from typing import Self

import torch
from torch import nn


class MembershipNet(nn.Module):
    def __init__(self, clusters: int, hidden_channels: int = 16):
        super().__init__()
        if clusters < 2 or hidden_channels < 1:
            raise ValueError(
                "at least two clusters and one hidden channel are required"
            )
        self.layers = nn.Sequential(
            nn.Conv2d(3, hidden_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels * 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels * 2, clusters, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.layers(inputs), dim=1)

    @classmethod
    def from_checkpoint(cls, path: str) -> Self:
        """Build model from the checkpoint.pt file created during training"""
        checkpoint = torch.load(
            "../output/models/checkpoint.pt",
            map_location=torch.device("cpu"),
        )
        model = cls(
            clusters=checkpoint["config"]["clusters"],
            hidden_channels=checkpoint["config"]["hidden_channels"],
        )
        model.load_state_dict(checkpoint["model_state"])
        return model

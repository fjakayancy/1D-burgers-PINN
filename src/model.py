from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_dim: int = 2, out_dim: int = 1, width: int = 64, depth: int = 5) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")

        layers = []
        last_dim = in_dim
        for _ in range(depth):
            linear = nn.Linear(last_dim, width)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.Tanh())
            last_dim = width

        final = nn.Linear(last_dim, out_dim)
        nn.init.xavier_normal_(final.weight)
        nn.init.zeros_(final.bias)
        layers.append(final)
        self.net = nn.Sequential(*layers)

    def forward(self, tx: torch.Tensor) -> torch.Tensor:
        return self.net(tx)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


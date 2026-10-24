from typing import final

import torch

from analog.branch import Branch


@final
class Background(torch.nn.Module):
    """
    Background is the cascade submodel that separates cells which may belong to an
    object from uninteresting ones, every layer looking at the features together
    with the verdict of the layer before it, as TAPe+ML v3 stacks its background
    layers.
    """

    def __init__(self, depth: int, width: int, layers: int):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [Branch(depth + 1, width, 1, -0.69) for _ in range(layers)]
        )

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        verdicts = [torch.full_like(grid[:, :1], 9.0)]
        for layer in self.layers:
            verdicts.append(layer(torch.cat([grid, torch.sigmoid(verdicts[-1])], 1)))
        return torch.stack(verdicts[1:])

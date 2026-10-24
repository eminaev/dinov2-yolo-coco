from typing import final

import torch

from analog.background import Background
from analog.heads import Heads
from analog.refinement import Refinement


@final
class Stage(torch.nn.Module):
    """
    Stage is the set of trainable submodels that serve one pyramid level: the
    background cascade, the first pointer that hears its last verdict, and the
    second pointer that refines the boxes the first one found.
    """

    def __init__(self, depth: int, width: int, layers: int):
        super().__init__()
        self.background = Background(depth, width, layers)
        self.pointer = Heads(depth + 1, width)
        self.refinement = Refinement(depth, width, 7)

    def forward(self, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        verdicts = self.background(grid)
        heat, pointer = self.pointer(torch.cat([grid, torch.sigmoid(verdicts[-1])], 1))
        return verdicts, heat, pointer

    def refined(
        self, grid: torch.Tensor, boxes: torch.Tensor, owners: torch.Tensor, stride: float
    ) -> torch.Tensor:
        return self.refinement(grid, boxes, owners, stride)

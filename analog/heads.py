from typing import final

import torch

from analog.branch import Branch


@final
class Heads(torch.nn.Module):
    """
    Heads are the two small trainable submodels of the coordinator: the background
    submodel separates object centers from everything else, and the pointer
    submodel points from a center cell to the box around the object.
    """

    def __init__(self, depth: int, width: int):
        super().__init__()
        self.background = Branch(depth, width, 1, -2.19)
        self.pointer = Branch(depth, width, 4, 0.0)

    def forward(self, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.background(grid), self.pointer(grid)

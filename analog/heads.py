from typing import final

import torch


@final
class Heads(torch.nn.Module):
    """
    Heads are the two small trainable submodels of the coordinator: the background
    submodel separates object centers from everything else, and the pointer
    submodel points from a center cell to the box around the object.
    """

    def __init__(self, depth: int, width: int):
        super().__init__()
        self.background = self.__branch(depth, width, 1, -2.19)
        self.pointer = self.__branch(depth, width, 4, 0.0)

    def forward(self, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.background(grid), self.pointer(grid)

    def __branch(self, depth: int, width: int, outputs: int, bias: float) -> torch.nn.Sequential:
        branch = torch.nn.Sequential(
            torch.nn.Conv2d(depth, width, 1, bias=False),
            torch.nn.BatchNorm2d(width),
            torch.nn.ReLU(),
            torch.nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            torch.nn.BatchNorm2d(width),
            torch.nn.ReLU(),
            torch.nn.Conv2d(width, outputs, 1),
        )
        torch.nn.init.constant_(branch[-1].bias, bias)
        return branch

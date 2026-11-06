from typing import final

import torch


@final
class Rung(torch.nn.Sequential):
    """
    Rung is one step of the ladder: an entry that changes the resolution of the
    grid, followed by a pointwise projection onto the common width and a look at
    the neighbouring cells.
    """

    def __init__(self, entry: torch.nn.Module, depth: int, width: int):
        super().__init__(
            entry,
            torch.nn.Conv2d(depth, width, 1, bias=False),
            torch.nn.BatchNorm2d(width),
            torch.nn.SiLU(),
            torch.nn.Conv2d(width, width, 3, padding=1, bias=False),
            torch.nn.BatchNorm2d(width),
            torch.nn.SiLU(),
        )

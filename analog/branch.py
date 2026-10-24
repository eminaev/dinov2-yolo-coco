from typing import final

import torch


@final
class Branch(torch.nn.Sequential):
    """
    Branch is the smallest building block of every submodel: a pointwise mixing of
    features, a look at the neighbouring cells, and a pointwise verdict that starts
    from a chosen prior.
    """

    def __init__(self, depth: int, width: int, outputs: int, bias: float):
        super().__init__(
            torch.nn.Conv2d(depth, width, 1, bias=False),
            torch.nn.BatchNorm2d(width),
            torch.nn.ReLU(),
            torch.nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            torch.nn.BatchNorm2d(width),
            torch.nn.ReLU(),
            torch.nn.Conv2d(width, outputs, 1),
        )
        torch.nn.init.constant_(self[-1].bias, bias)

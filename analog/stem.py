from typing import final

import torch


@final
class Stem(torch.nn.Sequential):
    """
    Stem is a small convolutional look at the raw pixels that keeps a quarter of
    their resolution, so fine edges that a vision transformer blurs inside its
    patches can still place the sides of boxes.
    """

    def __init__(self, width: int):
        super().__init__(
            torch.nn.Conv2d(3, 16, 3, 2, 1, bias=False),
            torch.nn.BatchNorm2d(16),
            torch.nn.SiLU(),
            torch.nn.Conv2d(16, 32, 3, 2, 1, bias=False),
            torch.nn.BatchNorm2d(32),
            torch.nn.SiLU(),
            torch.nn.Conv2d(32, width, 3, 1, 1, bias=False),
            torch.nn.BatchNorm2d(width),
            torch.nn.SiLU(),
        )

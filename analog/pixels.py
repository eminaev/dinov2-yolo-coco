from typing import final

import torch


@final
class Pixels:
    """
    Pixels is the baseline representation that passes RGB values through untouched.
    """

    def grid(self, images: torch.Tensor) -> torch.Tensor:
        return images

    def depth(self) -> int:
        return 3

    def size(self) -> int:
        return 0

from typing import Protocol

import torch


class Representation(Protocol):
    """
    Representation turns a batch of RGB images into a spatial grid of features
    that recognition models consume instead of raw pixels.
    """

    def grid(self, images: torch.Tensor) -> torch.Tensor: ...

    def depth(self) -> int: ...

    def size(self) -> int: ...

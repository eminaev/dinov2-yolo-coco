from typing import Protocol

import torch


class Pyramid(Protocol):
    """
    Pyramid turns a batch of RGB images into feature grids of one depth at several
    resolutions, from the finest to the coarsest, so that objects of every size
    find a level where they span a comfortable number of cells.
    """

    def grids(self, images: torch.Tensor) -> list[torch.Tensor]: ...

    def depth(self) -> int: ...

    def size(self) -> int: ...

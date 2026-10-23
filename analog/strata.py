from typing import final

import torch
import torch.nn.functional as fn

from analog.representation import Representation


@final
class Strata:
    """
    Strata are a pyramid built from a single pass of a representation by averaging
    its grid over growing squares of cells, which adds coarse levels for large
    objects without parameters and almost without computation.
    """

    def __init__(self, representation: Representation, factors: tuple[int, ...]):
        self.representation = representation
        self.factors = factors

    def grids(self, images: torch.Tensor) -> list[torch.Tensor]:
        grid = self.representation.grid(images)
        return [
            fn.avg_pool2d(grid, factor, ceil_mode=True) if factor > 1 else grid
            for factor in self.factors
        ]

    def depth(self) -> int:
        return self.representation.depth()

    def size(self) -> int:
        return self.representation.size()

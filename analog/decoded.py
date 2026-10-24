from typing import final

import torch

from analog.fractal import Fractal
from analog.pyramid import Pyramid


@final
class Decoded:
    """
    Decoded is a pyramid that never sees the original pixels, only the image that
    fractal compression rebuilds from its code.
    """

    def __init__(self, pyramid: Pyramid, fractal: Fractal):
        self.pyramid = pyramid
        self.fractal = fractal

    def grids(self, images: torch.Tensor) -> list[torch.Tensor]:
        return self.pyramid.grids(self.fractal.image(images))

    def depth(self) -> int:
        return self.pyramid.depth()

    def size(self) -> int:
        return self.pyramid.size()

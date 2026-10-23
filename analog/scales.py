from typing import final

import torch
import torch.nn.functional as fn

from analog.representation import Representation


@final
class Scales:
    """
    Scales are a pyramid built by encoding the same image resized to several sides,
    so that small objects are seen in more detail and large ones in more context.
    """

    def __init__(self, representation: Representation, sides: tuple[int, ...]):
        self.representation = representation
        self.sides = sides

    def grids(self, images: torch.Tensor) -> list[torch.Tensor]:
        return [
            self.representation.grid(
                images
                if side == images.shape[-1]
                else fn.interpolate(
                    images, size=(side, side), mode="bilinear", antialias=side < images.shape[-1]
                )
            )
            for side in self.sides
        ]

    def depth(self) -> int:
        return self.representation.depth()

    def size(self) -> int:
        return self.representation.size()

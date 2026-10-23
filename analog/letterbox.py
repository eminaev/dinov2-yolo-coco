from typing import final

import numpy
import torch
from PIL import Image


@final
class Letterbox:
    """
    Letterbox fits a picture into a square by scaling its longer side to the side
    of the square and padding the rest with gray below and to the right, so that
    square pixels map back to original pixels by one scale factor.
    """

    def __init__(self, side: int):
        self.side = side

    def image(self, picture: Image.Image) -> torch.Tensor:
        canvas = Image.new("RGB", (self.side, self.side), (114, 114, 114))
        canvas.paste(
            picture.convert("RGB").resize(
                (
                    max(1, round(picture.width * self.scale(picture))),
                    max(1, round(picture.height * self.scale(picture))),
                ),
                Image.BILINEAR,
            ),
            (0, 0),
        )
        return torch.from_numpy(numpy.asarray(canvas).copy()).permute(2, 0, 1)

    def scale(self, picture: Image.Image) -> float:
        return self.side / max(picture.size)

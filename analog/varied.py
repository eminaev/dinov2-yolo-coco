from typing import final

import torch
import torch.nn.functional as fn

from analog.scenes import Scenes


@final
class Varied(torch.utils.data.Dataset):
    """
    Varied scenes show the training pictures differently every time: mirrored
    left to right in half of the cases and rescaled by a random factor, cropped
    at a random place when they grow and put at a random place on gray when they
    shrink, with the boxes moved along and the ones that leave the square dropped.
    """

    def __init__(self, scenes: Scenes, low: float, high: float):
        self.scenes = scenes
        self.low = low
        self.high = high

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, float, int]:
        image, boxes, scale, identifier = self.scenes[index]
        side = image.shape[-1]
        factor = self.low + (self.high - self.low) * float(torch.rand(1))
        size = max(1, round(side * factor))
        top, left = (
            int(torch.randint(min(0, side - size), max(0, side - size) + 1, (1,))) for _ in range(2)
        )
        canvas = torch.full((3, side, side), 114.0)
        canvas[:, max(0, top) : min(side, top + size), max(0, left) : min(side, left + size)] = (
            image.float()
            if size == side
            else fn.interpolate(
                image[None].float(), size=(size, size), mode="bilinear", antialias=True
            )[0]
        )[:, max(0, -top) : min(size, side - top), max(0, -left) : min(size, side - left)]
        moved = torch.cat(
            [
                boxes[:, :1],
                (boxes[:, 1:] * size / side + torch.tensor([left, top, left, top])).clamp(0, side),
            ],
            1,
        )
        kept = moved[((moved[:, 3] - moved[:, 1]) > 2) & ((moved[:, 4] - moved[:, 2]) > 2)]
        if float(torch.rand(1)) < 0.5:
            return canvas.round().to(torch.uint8), kept, scale, identifier
        return (
            canvas.flip(-1).round().to(torch.uint8),
            torch.stack(
                [kept[:, 0], side - kept[:, 3], kept[:, 2], side - kept[:, 1], kept[:, 4]], 1
            ),
            scale,
            identifier,
        )

    def collated(
        self, batch: list[tuple[torch.Tensor, torch.Tensor, float, int]]
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        return self.scenes.collated(batch)

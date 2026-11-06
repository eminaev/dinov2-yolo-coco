from typing import final

import torch

from analog.varied import Varied


@final
class Mosaic(torch.utils.data.Dataset):
    """
    Mosaic shows, with a given chance, four varied training pictures at once: they
    meet at a random point of a square twice as large, each touching it with one
    corner, and the middle of that square, of the usual side, becomes the picture,
    so every example holds more objects, more contexts and more objects cut by the
    border. Otherwise it shows one varied picture.
    """

    def __init__(self, varied: Varied, chance: float):
        self.varied = varied
        self.chance = chance

    def __len__(self) -> int:
        return len(self.varied)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, float, int]:
        if float(torch.rand(1)) >= self.chance:
            return self.varied[index]
        items = [self.varied[index]] + [
            self.varied[int(torch.randint(len(self.varied), (1,)))] for _ in range(3)
        ]
        side = items[0][0].shape[-1]
        row, column = (int(torch.randint(side // 2, side + side // 2 + 1, (1,))) for _ in range(2))
        canvas = torch.full((3, 2 * side, 2 * side), 114, dtype=torch.uint8)
        corners = [
            (row - side, column - side),
            (row - side, column),
            (row, column - side),
            (row, column),
        ]
        for (image, _, _, _), (top, left) in zip(items, corners, strict=True):
            canvas[:, max(0, top) : top + side, max(0, left) : left + side] = image[
                :, max(0, -top) :, max(0, -left) :
            ][:, : 2 * side - max(0, top), : 2 * side - max(0, left)]
        moved = torch.cat(
            [
                torch.cat(
                    [
                        boxes[:, :1],
                        (boxes[:, 1:] + torch.tensor([left, top, left, top]) - side // 2).clamp(
                            0, side
                        ),
                    ],
                    1,
                )
                for (_, boxes, _, _), (top, left) in zip(items, corners, strict=True)
            ]
        )
        return (
            canvas[:, side // 2 : side // 2 + side, side // 2 : side // 2 + side].clone(),
            moved[((moved[:, 3] - moved[:, 1]) > 2) & ((moved[:, 4] - moved[:, 2]) > 2)],
            items[0][2],
            items[0][3],
        )

    def collated(
        self, batch: list[tuple[torch.Tensor, torch.Tensor, float, int]]
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        return self.varied.collated(batch)

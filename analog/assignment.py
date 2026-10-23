from typing import final

import torch


@final
class Assignment:
    """
    Assignment sends every object of a scene to the one pyramid level where its
    longer side spans closest to the preferred number of cells.
    """

    def __init__(self, boxes: torch.Tensor, strides: tuple[float, ...], span: float):
        self.objects = boxes
        self.strides = strides
        self.span = span

    def levels(self) -> torch.Tensor:
        return (
            (
                torch.log2(
                    torch.maximum(
                        self.objects[:, 3] - self.objects[:, 1],
                        self.objects[:, 4] - self.objects[:, 2],
                    )
                    .clamp(min=1.0)
                    .view(-1, 1)
                    / (torch.tensor(self.strides).view(1, -1) * self.span)
                )
            )
            .abs()
            .argmin(1)
        )

    def boxes(self, level: int) -> torch.Tensor:
        return self.objects[self.levels() == level]

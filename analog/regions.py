from typing import final

import torch
import torch.nn.functional as fn


@final
class Regions:
    """
    Regions are feature vectors averaged over the grid cells that every box covers,
    taken from an integral image so that any number of boxes costs four lookups each.
    """

    def __init__(self, grid: torch.Tensor, stride: float):
        self.grid = grid
        self.stride = stride

    def vectors(self, boxes: list[torch.Tensor]) -> torch.Tensor:
        integral = fn.pad(self.grid.float().cumsum(2).cumsum(3), (1, 0, 1, 0))
        rows, columns = self.grid.shape[2:]
        return torch.cat(
            [torch.zeros(0, self.grid.shape[1], device=self.grid.device)]
            + [
                self.__means(integral[index], box.to(self.grid.device), rows, columns)
                for index, box in enumerate(boxes)
            ]
        )

    def __means(
        self, table: torch.Tensor, box: torch.Tensor, rows: int, columns: int
    ) -> torch.Tensor:
        left = (box[:, 0] / self.stride).floor().long().clamp(0, columns - 1)
        top = (box[:, 1] / self.stride).floor().long().clamp(0, rows - 1)
        right = torch.maximum((box[:, 2] / self.stride).ceil().long(), left + 1).clamp(max=columns)
        bottom = torch.maximum((box[:, 3] / self.stride).ceil().long(), top + 1).clamp(max=rows)
        return (
            (
                table[:, bottom, right]
                - table[:, top, right]
                - table[:, bottom, left]
                + table[:, top, left]
            )
            / ((right - left) * (bottom - top))
        ).T

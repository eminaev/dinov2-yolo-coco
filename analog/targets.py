from typing import final

import torch


@final
class Targets:
    """
    Targets are what the detection heads should see for one scene on a square grid
    of cells: a gaussian heat around every object center and, in every center cell,
    the offset of the center inside the cell and the logarithmic box size in cells.
    """

    def __init__(self, boxes: torch.Tensor, cells: int, stride: float):
        self.boxes = boxes
        self.cells = cells
        self.stride = stride

    def heat(self) -> torch.Tensor:
        columns, rows, width, height = self.__geometry()
        span = torch.arange(self.cells, dtype=torch.float32)
        return torch.cat(
            [
                torch.zeros(1, self.cells, self.cells),
                torch.exp(
                    -((span.view(1, 1, -1) - columns.floor().view(-1, 1, 1)) ** 2)
                    / (2 * (width / 6).clamp(min=0.5).view(-1, 1, 1) ** 2)
                    - ((span.view(1, -1, 1) - rows.floor().view(-1, 1, 1)) ** 2)
                    / (2 * (height / 6).clamp(min=0.5).view(-1, 1, 1) ** 2)
                ),
            ]
        ).amax(0)

    def pointer(self) -> torch.Tensor:
        columns, rows, width, height = self.__geometry()
        pointer = torch.zeros(4, self.cells, self.cells)
        for index in (width * height).argsort(descending=True).tolist():
            pointer[:, int(rows[index]), int(columns[index])] = torch.stack(
                [
                    columns[index] - columns[index].floor(),
                    rows[index] - rows[index].floor(),
                    width[index].clamp(min=1e-3).log(),
                    height[index].clamp(min=1e-3).log(),
                ]
            )
        return pointer

    def mask(self) -> torch.Tensor:
        columns, rows, _, _ = self.__geometry()
        mask = torch.zeros(self.cells, self.cells, dtype=torch.bool)
        mask[rows.long(), columns.long()] = True
        return mask

    def __geometry(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        boxes = self.boxes.float().cpu() / self.stride
        return (
            ((boxes[:, 1] + boxes[:, 3]) / 2).clamp(0, self.cells - 1e-3),
            ((boxes[:, 2] + boxes[:, 4]) / 2).clamp(0, self.cells - 1e-3),
            boxes[:, 3] - boxes[:, 1],
            boxes[:, 4] - boxes[:, 2],
        )

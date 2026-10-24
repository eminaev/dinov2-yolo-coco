import math
from typing import final

import torch


@final
class Cover:
    """
    Cover is the set of grid cells that the objects of one scene lie on, which the
    background submodel must keep, every object owning at least the cell it sits in.
    """

    def __init__(self, boxes: torch.Tensor, cells: int, stride: float):
        self.boxes = boxes
        self.cells = cells
        self.stride = stride

    def mask(self) -> torch.Tensor:
        mask = torch.zeros(self.cells, self.cells, dtype=torch.bool)
        for _, left, top, right, bottom in (self.boxes.float().cpu() / self.stride).tolist():
            column = min(max(int(left), 0), self.cells - 1)
            row = min(max(int(top), 0), self.cells - 1)
            mask[
                row : min(max(math.ceil(bottom), row + 1), self.cells),
                column : min(max(math.ceil(right), column + 1), self.cells),
            ] = True
        return mask

from typing import final

import torch


@final
class Lattice:
    """
    Lattice is the box that every cell of a pointer map points to, decoded from the
    offset of the center inside the cell and the logarithmic size in cells.
    """

    def __init__(self, pointer: torch.Tensor, stride: float):
        self.pointer = pointer
        self.stride = stride

    def boxes(self) -> torch.Tensor:
        rows, columns = self.pointer.shape[2:]
        across = (
            torch.arange(columns, device=self.pointer.device).view(1, 1, -1) + self.pointer[:, 0]
        ) * self.stride
        down = (
            torch.arange(rows, device=self.pointer.device).view(1, -1, 1) + self.pointer[:, 1]
        ) * self.stride
        width = self.pointer[:, 2].clamp(max=8).exp() * self.stride
        height = self.pointer[:, 3].clamp(max=8).exp() * self.stride
        return torch.stack(
            [across - width / 2, down - height / 2, across + width / 2, down + height / 2], 3
        ).flatten(1, 2)

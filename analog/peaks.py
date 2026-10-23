from typing import final

import torch
import torch.nn.functional as fn


@final
class Peaks:
    """
    Peaks are the most confident local maxima of the heat map, each decoded into
    a box by the offset and size that the pointer submodel predicts in its cell.
    """

    def __init__(self, heat: torch.Tensor, pointer: torch.Tensor, stride: float, count: int):
        self.heat = heat
        self.pointer = pointer
        self.stride = stride
        self.count = count

    def scores(self) -> torch.Tensor:
        return self.__top()[0]

    def boxes(self) -> torch.Tensor:
        indices = self.__top()[1]
        values = self.pointer.flatten(2).gather(2, indices[:, None, :].expand(-1, 4, -1))
        across = (indices % self.heat.shape[3] + values[:, 0]) * self.stride
        down = (indices // self.heat.shape[3] + values[:, 1]) * self.stride
        width = values[:, 2].clamp(max=8).exp() * self.stride
        height = values[:, 3].clamp(max=8).exp() * self.stride
        return torch.stack(
            [across - width / 2, down - height / 2, across + width / 2, down + height / 2], 2
        )

    def __top(self) -> tuple[torch.Tensor, torch.Tensor]:
        probability = torch.sigmoid(self.heat)
        return (
            (probability * (fn.max_pool2d(probability, 3, 1, 1) == probability))
            .flatten(1)
            .topk(min(self.count, probability[0].numel()), dim=1)
        )

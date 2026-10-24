from typing import final

import torch


@final
class Views:
    """
    Views are the three regions through which the proto-cluster layers look at a
    box: the box itself, its center half, and its surroundings half as wide again.
    """

    def __init__(self, boxes: torch.Tensor):
        self.objects = boxes

    def boxes(self) -> list[torch.Tensor]:
        return [self.__scaled(factor) for factor in (1.0, 0.5, 1.5)]

    def __scaled(self, factor: float) -> torch.Tensor:
        center = (self.objects[..., :2] + self.objects[..., 2:]) / 2
        half = (self.objects[..., 2:] - self.objects[..., :2]) * factor / 2
        return torch.cat([center - half, center + half], -1)

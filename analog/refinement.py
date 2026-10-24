from typing import final

import torch
from torchvision.ops import roi_align


@final
class Refinement(torch.nn.Module):
    """
    Refinement is the second pointer submodel: it looks at the features inside every
    candidate box found by the first pointer and moves the box edges onto the object,
    which is the second level of refinement that TAPe+ML v3 deploys on COCO.
    """

    def __init__(self, depth: int, width: int, size: int):
        super().__init__()
        self.size = size
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv2d(depth, width, 1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(width, width, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
            torch.nn.Linear(width * size * size, 4),
        )
        torch.nn.init.zeros_(self.encoder[-1].weight)
        torch.nn.init.zeros_(self.encoder[-1].bias)

    def forward(
        self, grid: torch.Tensor, boxes: torch.Tensor, owners: torch.Tensor, stride: float
    ) -> torch.Tensor:
        shift = self.encoder(
            roi_align(
                grid.float(),
                torch.cat([owners[:, None].to(boxes), boxes], 1).float(),
                self.size,
                1 / stride,
                aligned=True,
            )
        ).float()
        width = (boxes[:, 2] - boxes[:, 0]).clamp(min=1.0)
        height = (boxes[:, 3] - boxes[:, 1]).clamp(min=1.0)
        across = (boxes[:, 0] + boxes[:, 2]) / 2 + shift[:, 0] * width
        down = (boxes[:, 1] + boxes[:, 3]) / 2 + shift[:, 1] * height
        span = width * shift[:, 2].clamp(-4, 4).exp() / 2
        rise = height * shift[:, 3].clamp(-4, 4).exp() / 2
        return torch.stack([across - span, down - rise, across + span, down + rise], 1)

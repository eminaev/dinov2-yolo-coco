import math
from typing import final

import torch
import torch.nn.functional as fn


@final
class Relations:
    """
    Relations is a fixed, untrained stand-in for the proprietary TAPe encoder.
    It describes every cell of an image by contrast-normalised orientation energy
    and colour opponency, then by how that cell resembles and differs from its
    eight neighbours, so relations between visual elements are explicit at the
    input instead of being rediscovered by a network.
    """

    def __init__(self, cell: int, scales: tuple[float, ...], orientations: int):
        self.cell = cell
        self.scales = scales
        self.orientations = orientations

    def grid(self, images: torch.Tensor) -> torch.Tensor:
        luminance = images.mean(1, keepdim=True)
        orientation = fn.avg_pool2d(
            torch.cat([self.__energy(luminance, scale) for scale in self.scales], 1), self.cell
        )
        orientation = orientation / (orientation.norm(dim=1, keepdim=True) + 1e-6)
        tone = fn.avg_pool2d(
            torch.cat(
                [
                    luminance,
                    images[:, 0:1] - images[:, 1:2],
                    (images[:, 0:1] + images[:, 1:2]) / 2 - images[:, 2:3],
                ],
                1,
            ),
            self.cell,
        )
        shifts = [(row, column) for row in (-1, 0, 1) for column in (-1, 0, 1) if row or column]
        return torch.cat(
            [orientation, tone[:, 1:] * 4]
            + [
                (orientation * self.__neighbour(orientation, row, column)).sum(1, keepdim=True)
                for row, column in shifts
            ]
            + [
                torch.tanh((tone - self.__neighbour(tone, row, column)) * 8)
                for row, column in shifts
            ],
            1,
        )

    def depth(self) -> int:
        return len(self.scales) * self.orientations + 2 + 8 + 8 * 3

    def size(self) -> int:
        return 0

    def __energy(self, luminance: torch.Tensor, scale: float) -> torch.Tensor:
        radius = math.ceil(3 * scale)
        line = torch.exp(
            -(
                torch.arange(-radius, radius + 1, dtype=luminance.dtype, device=luminance.device)
                ** 2
            )
            / (2 * scale**2)
        )
        line = line / line.sum()
        blurred = fn.conv2d(
            fn.conv2d(
                fn.pad(luminance, (radius, radius, radius, radius), mode="reflect"),
                line.view(1, 1, 1, -1),
            ),
            line.view(1, 1, -1, 1),
        )
        padded = fn.pad(blurred, (1, 1, 1, 1), mode="replicate")
        horizontal = (padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]) / 2
        vertical = (padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]) / 2
        magnitude = torch.sqrt(horizontal**2 + vertical**2 + 1e-12) * scale
        angle = torch.atan2(vertical, horizontal)
        return torch.cat(
            [
                magnitude
                * torch.relu(torch.cos(2 * (angle - math.pi * index / self.orientations))) ** 2
                for index in range(self.orientations)
            ],
            1,
        )

    def __neighbour(self, grid: torch.Tensor, row: int, column: int) -> torch.Tensor:
        return fn.pad(grid, (1, 1, 1, 1), mode="replicate")[
            :, :, 1 + row : grid.shape[2] + 1 + row, 1 + column : grid.shape[3] + 1 + column
        ]

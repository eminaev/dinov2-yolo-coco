from typing import final

import torch

from analog.rung import Rung


@final
class Ladder(torch.nn.Module):
    """
    Ladder is the simple feature pyramid of ViTDet: one grid of a plain vision
    transformer is upsampled by a learned deconvolution, kept, and downsampled by
    pooling, so a detection head gets a finer level for small objects and a
    coarser one for large objects without a multi-scale backbone. It takes the
    pictures only to share its interface with a rooted ladder and ignores them.
    """

    def __init__(self, depth: int, width: int):
        super().__init__()
        self.steps = torch.nn.ModuleList(
            [
                Rung(torch.nn.ConvTranspose2d(depth, depth, 2, 2), depth, width),
                Rung(torch.nn.Identity(), depth, width),
                Rung(torch.nn.MaxPool2d(2), depth, width),
            ]
        )

    def forward(self, grid: torch.Tensor, pictures: torch.Tensor) -> list[torch.Tensor]:
        return [step(grid) for step in self.steps]

    def groups(self, rate: float) -> list[dict]:
        return [{"params": list(self.parameters()), "lr": rate}]

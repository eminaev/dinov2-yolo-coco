from typing import final

import torch

from analog.ladder import Ladder
from analog.rooted import Rooted


@final
class Thawed(torch.nn.Module):
    """
    Thawed is a ladder preceded by the upper blocks of a pretrained vision
    transformer, which keep learning at a tenth of the ladder rate so that
    detection can sharpen their features without erasing what pretraining taught
    them.
    """

    def __init__(
        self,
        blocks: torch.nn.Sequential,
        norm: torch.nn.Module,
        ladder: Ladder | Rooted,
        patch: int,
    ):
        super().__init__()
        self.blocks = blocks
        self.norm = norm
        self.ladder = ladder
        self.patch = patch

    def forward(self, tokens: torch.Tensor, pictures: torch.Tensor) -> list[torch.Tensor]:
        rows = pictures.shape[2] // self.patch
        columns = pictures.shape[3] // self.patch
        with torch.autocast("cuda", torch.bfloat16, tokens.is_cuda):
            features = self.norm(self.blocks(tokens))
        return self.ladder(
            features[:, -rows * columns :]
            .float()
            .transpose(1, 2)
            .reshape(tokens.shape[0], tokens.shape[2], rows, columns),
            pictures,
        )

    def groups(self, rate: float) -> list[dict]:
        return [
            {"params": [*self.blocks.parameters(), *self.norm.parameters()], "lr": rate / 10},
            *self.ladder.groups(rate),
        ]

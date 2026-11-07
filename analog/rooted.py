from typing import final

import torch
import torch.nn.functional as fn

from analog.ladder import Ladder
from analog.stem import Stem
from analog.valve import Valve


@final
class Rooted(torch.nn.Module):
    """
    Rooted is a ladder whose two finest steps also hear the stem that looks at
    raw pixels. The stem enters through projections that start at zero, so
    training begins from the ladder alone and lets the pixels in only as far as
    they help.
    """

    def __init__(self, ladder: Ladder, stem: Stem, depth: int, width: int):
        super().__init__()
        self.ladder = ladder
        self.stem = stem
        self.projections = torch.nn.ModuleList([Valve(depth, width) for _ in range(2)])

    def forward(self, grid: torch.Tensor, pictures: torch.Tensor) -> list[torch.Tensor]:
        steps = self.ladder(grid, pictures)
        roots = self.stem(pictures)
        return [
            step
            + projection(
                fn.interpolate(roots, size=step.shape[-2:], mode="bilinear", antialias=True)
            )
            for step, projection in zip(steps, self.projections, strict=False)
        ] + steps[len(self.projections) :]

    def groups(self, rate: float) -> list[dict]:
        return [{"params": list(self.parameters()), "lr": rate}]

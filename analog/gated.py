from typing import final

import torch

from analog.peaks import Peaks
from analog.stage import Stage


@final
class Gated(torch.nn.Module):
    """
    Gated is a trained stage behind the thresholds of its background cascade, which
    were chosen without any gradient so that every layer keeps almost all object
    cells while discarding as much background as it can.
    """

    def __init__(self, stage: Stage, thresholds: torch.Tensor):
        super().__init__()
        self.stage = stage
        self.register_buffer("thresholds", thresholds)

    def found(
        self, grid: torch.Tensor, stride: float, count: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        verdicts, heat, pointer = self.stage(grid)
        peaks = Peaks(
            heat.float().masked_fill(
                ~(torch.sigmoid(verdicts.float()) >= self.thresholds.view(-1, 1, 1, 1, 1)).all(0),
                -30.0,
            ),
            pointer.float(),
            stride,
            count,
        )
        boxes = peaks.boxes()
        return (
            self.stage.refined(
                grid,
                boxes.flatten(0, 1),
                torch.arange(boxes.shape[0], device=boxes.device).repeat_interleave(boxes.shape[1]),
                stride,
            ).view_as(boxes),
            peaks.scores(),
        )

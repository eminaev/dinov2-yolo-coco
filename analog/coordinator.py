from typing import final

import torch

from analog.peaks import Peaks
from analog.prototypes import Centroids
from analog.regions import Regions
from analog.representation import Representation


@final
class Coordinator:
    """
    Coordinator is the assembled analog of the TAPe+ML recognition core: one
    representation feeds the background and pointer submodels, and the boxes
    they find are named by gradient-free class prototypes.
    """

    def __init__(
        self,
        representation: Representation,
        heads: torch.nn.Module,
        centroids: Centroids,
        device: str,
    ):
        self.representation = representation
        self.heads = heads
        self.centroids = centroids
        self.device = device

    def size(self) -> int:
        return (
            sum(parameter.numel() for parameter in self.heads.parameters()) + self.centroids.size()
        )

    def detections(self, images: torch.Tensor) -> list[torch.Tensor]:
        with (
            torch.no_grad(),
            torch.autocast("cuda", torch.bfloat16, self.device.startswith("cuda")),
        ):
            grid = self.representation.grid(images.to(self.device).float() / 255).float()
            stride = images.shape[-1] / grid.shape[-1]
            peaks = Peaks(*[part.float() for part in self.heads(grid)], stride, 100)
            boxes = peaks.boxes()
            scores = self.centroids.scores(
                Regions(grid, stride).vectors(list(boxes))[:, :, None, None]
            )
            chances = torch.softmax(scores / 0.05, 1).topk(min(3, scores.shape[1]), dim=1)
        return list(
            torch.cat(
                [
                    boxes.flatten(0, 1)[:, None, :].expand(-1, chances.values.shape[1], -1),
                    (peaks.scores().flatten()[:, None] * chances.values)[:, :, None],
                    chances.indices[:, :, None].float(),
                ],
                2,
            )
            .view(images.shape[0], -1, 6)
            .cpu()
            .unbind(0)
        )

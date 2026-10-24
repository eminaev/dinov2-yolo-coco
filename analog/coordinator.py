from pathlib import Path
from typing import final

import torch

from analog.peaks import Peaks
from analog.prototypes import Centroids
from analog.pyramid import Pyramid
from analog.regions import Regions


@final
class Coordinator:
    """
    Coordinator is the assembled analog of the TAPe+ML recognition core: every
    level of one pyramid feeds the shared background and pointer submodels, the
    most confident peaks of all levels compete together, and the boxes that win
    are named by gradient-free class prototypes.
    """

    def __init__(
        self,
        pyramid: Pyramid,
        heads: torch.nn.ModuleList,
        centroids: Centroids,
        device: str,
    ):
        self.pyramid = pyramid
        self.heads = heads
        self.centroids = centroids
        self.device = device

    def size(self) -> int:
        return (
            sum(parameter.numel() for parameter in self.heads.parameters()) + self.centroids.size()
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"heads": self.heads, "centroids": self.centroids}, path)

    def detections(self, images: torch.Tensor) -> list[torch.Tensor]:
        with (
            torch.no_grad(),
            torch.autocast("cuda", torch.bfloat16, self.device.startswith("cuda")),
        ):
            found = [
                self.__found(head, grid.float(), images.shape[-1] / grid.shape[-1])
                for head, grid in zip(
                    self.heads,
                    self.pyramid.grids(images.to(self.device).float() / 255),
                    strict=True,
                )
            ]
            boxes, confidence, vectors = (torch.cat(part, 1) for part in zip(*found, strict=True))
            keep = confidence.topk(min(100, confidence.shape[1]), dim=1).indices
            boxes = boxes.gather(1, keep[:, :, None].expand(-1, -1, 4))
            scores = self.centroids.scores(
                vectors.gather(1, keep[:, :, None].expand(-1, -1, vectors.shape[2])).flatten(0, 1)[
                    :, :, None, None
                ]
            )
            chances = torch.softmax(scores / 0.05, 1).topk(min(3, scores.shape[1]), dim=1)
        return list(
            torch.cat(
                [
                    boxes.flatten(0, 1)[:, None, :].expand(-1, chances.values.shape[1], -1),
                    (confidence.gather(1, keep).flatten()[:, None] * chances.values)[:, :, None],
                    chances.indices[:, :, None].float(),
                ],
                2,
            )
            .view(images.shape[0], -1, 6)
            .cpu()
            .unbind(0)
        )

    def __found(
        self, head: torch.nn.Module, grid: torch.Tensor, stride: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        peaks = Peaks(*[part.float() for part in head(grid)], stride, 100)
        boxes = peaks.boxes()
        return (
            boxes,
            peaks.scores(),
            Regions(grid, stride).vectors(list(boxes)).view(boxes.shape[0], boxes.shape[1], -1),
        )

from pathlib import Path
from typing import final

import torch
from torchvision.ops import batched_nms

from analog.assignment import Assignment
from analog.prototypes import Centroids
from analog.pyramid import Pyramid
from analog.regions import Regions
from analog.views import Views


@final
class Core:
    """
    Core is the assembled analog of the TAPe+ML v3 coordinator: on every level the
    background cascade discards uninteresting cells, the first pointer finds
    candidate objects among the rest, the second pointer refines their boxes, three
    proto-cluster layers name them without any gradient, and duplicates of the same
    object are suppressed at the end.
    """

    def __init__(
        self,
        pyramid: Pyramid,
        gates: torch.nn.ModuleList,
        centroids: list[Centroids],
        device: str,
    ):
        self.pyramid = pyramid
        self.gates = gates
        self.centroids = centroids
        self.device = device

    def size(self) -> int:
        return sum(parameter.numel() for parameter in self.gates.parameters()) + sum(
            centroid.size() for centroid in self.centroids
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"gates": self.gates, "centroids": self.centroids}, path)

    def detections(self, images: torch.Tensor) -> list[torch.Tensor]:
        with (
            torch.no_grad(),
            torch.autocast("cuda", torch.bfloat16, self.device.startswith("cuda")),
        ):
            found = [
                self.__found(gate, grid.float(), images.shape[-1] / grid.shape[-1])
                for gate, grid in zip(
                    self.gates,
                    self.pyramid.grids(images.to(self.device).float() / 255),
                    strict=True,
                )
            ]
            boxes, confidence, *vectors = (torch.cat(part, 1) for part in zip(*found, strict=True))
            keep = confidence.topk(min(100, confidence.shape[1]), dim=1).indices
            scores = torch.stack(
                [
                    centroid.scores(
                        vector.gather(1, keep[:, :, None].expand(-1, -1, vector.shape[2])).flatten(
                            0, 1
                        )[:, :, None, None]
                    )
                    for centroid, vector in zip(self.centroids, vectors, strict=True)
                ]
            ).mean(0)
            chances = torch.softmax(scores / 0.05, 1).topk(min(3, scores.shape[1]), dim=1)
            rows = torch.cat(
                [
                    boxes.gather(1, keep[:, :, None].expand(-1, -1, 4))
                    .flatten(0, 1)[:, None, :]
                    .expand(-1, chances.values.shape[1], -1),
                    (confidence.gather(1, keep).flatten()[:, None] * chances.values)[:, :, None],
                    chances.indices[:, :, None].float(),
                ],
                2,
            ).view(images.shape[0], -1, 6)
        return [
            row[batched_nms(row[:, :4], row[:, 4], row[:, 5].long(), 0.6)].cpu() for row in rows
        ]

    def classified(
        self, images: torch.Tensor, boxes: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with (
            torch.no_grad(),
            torch.autocast("cuda", torch.bfloat16, self.device.startswith("cuda")),
        ):
            grids = [
                grid.float() for grid in self.pyramid.grids(images.to(self.device).float() / 255)
            ]
            strides = tuple(images.shape[-1] / grid.shape[-1] for grid in grids)
            truth = []
            vectors = [[], [], []]
            for level, grid in enumerate(grids):
                chosen = [Assignment(box, strides, 8).boxes(level) for box in boxes]
                truth.append(torch.cat([box[:, 0] for box in chosen]).long())
                for index, view in enumerate(
                    zip(*[Views(box[:, 1:]).boxes() for box in chosen], strict=True)
                ):
                    vectors[index].append(Regions(grid, strides[level]).vectors(list(view)))
            scores = torch.stack(
                [
                    centroid.scores(torch.cat(vector)[:, :, None, None])
                    for centroid, vector in zip(self.centroids, vectors, strict=True)
                ]
            ).mean(0)
        return torch.cat(truth), scores.argmax(1).cpu()

    def __found(
        self, gate: torch.nn.Module, grid: torch.Tensor, stride: float
    ) -> tuple[torch.Tensor, ...]:
        boxes, confidence = gate.found(grid, stride, 100)
        return (
            boxes,
            confidence,
            *[
                Regions(grid, stride).vectors(list(view)).view(boxes.shape[0], boxes.shape[1], -1)
                for view in Views(boxes).boxes()
            ],
        )

from typing import final

import torch

from analog.assignment import Assignment
from analog.coordinator import Coordinator
from analog.prototypes import Prototypes
from analog.pyramid import Pyramid
from analog.regions import Regions
from analog.scenes import Scenes
from analog.targets import Targets


@final
class Detection:
    """
    Detection trains the background and pointer submodels of every level of a
    frozen pyramid by gradient descent, shared or apart, each object taught on the
    level that suits its size, then forms class prototypes from the features inside true
    boxes without any gradient, as the TAPe+ML paper describes its classifier.
    """

    def __init__(
        self, epochs: int, heads: torch.nn.ModuleList, prototypes: Prototypes, device: str
    ):
        self.epochs = epochs
        self.heads = heads
        self.prototypes = prototypes
        self.device = device

    def detector(self, pyramid: Pyramid, scenes: Scenes, batch: int) -> Coordinator:
        heads = self.__trained(pyramid, scenes, batch).eval()
        vectors = []
        labels = []
        with torch.no_grad():
            for images, boxes, _, _ in torch.utils.data.DataLoader(
                scenes, batch, num_workers=8, collate_fn=scenes.collated
            ):
                grids = self.__grids(pyramid, images)
                strides = tuple(images.shape[-1] / grid.shape[-1] for grid in grids)
                for level, grid in enumerate(grids):
                    chosen = [Assignment(box, strides, 8).boxes(level) for box in boxes]
                    vectors.append(
                        Regions(grid, strides[level]).vectors([box[:, 1:] for box in chosen])
                    )
                    labels.append(torch.cat([box[:, 0] for box in chosen]).long())
        return Coordinator(
            pyramid,
            heads,
            self.prototypes.classifier(
                torch.cat(vectors)[:, :, None, None], torch.cat(labels).to(self.device)
            ),
            self.device,
        )

    def __trained(self, pyramid: Pyramid, scenes: Scenes, batch: int) -> torch.nn.ModuleList:
        heads = self.heads.to(self.device).train()
        loader = torch.utils.data.DataLoader(
            scenes, batch, shuffle=True, num_workers=8, collate_fn=scenes.collated
        )
        optimizer = torch.optim.AdamW(heads.parameters(), lr=2e-3, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 2e-3, total_steps=self.epochs * len(loader), pct_start=0.1
        )
        for _ in range(self.epochs):
            for images, boxes, _, _ in loader:
                grids = self.__grids(pyramid, images)
                strides = tuple(images.shape[-1] / grid.shape[-1] for grid in grids)
                terms = [
                    self.__terms(
                        head,
                        grid,
                        [
                            Targets(
                                Assignment(box, strides, 8).boxes(level),
                                grid.shape[-1],
                                strides[level],
                            )
                            for box in boxes
                        ],
                    )
                    for level, (head, grid) in enumerate(zip(heads, grids, strict=True))
                ]
                optimizer.zero_grad()
                (
                    sum(term[0] for term in terms) / max(1.0, sum(term[2] for term in terms))
                    + sum(term[1] for term in terms) / max(1.0, sum(term[3] for term in terms))
                ).backward()
                optimizer.step()
                schedule.step()
        return heads

    def __grids(self, pyramid: Pyramid, images: torch.Tensor) -> list[torch.Tensor]:
        with (
            torch.no_grad(),
            torch.autocast("cuda", torch.bfloat16, self.device.startswith("cuda")),
        ):
            return [grid.float() for grid in pyramid.grids(images.to(self.device).float() / 255)]

    def __terms(
        self, head: torch.nn.Module, grid: torch.Tensor, targets: list[Targets]
    ) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        logits, pointer = head(grid)
        heat = torch.stack([target.heat() for target in targets])[:, None].to(self.device)
        mask = torch.stack([target.mask() for target in targets])[:, None].to(self.device)
        chance = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
        positive = heat.eq(1).float()
        return (
            -(
                positive * (1 - chance) ** 2 * chance.log()
                + (1 - positive) * (1 - heat) ** 4 * chance**2 * (1 - chance).log()
            ).sum(),
            (
                (
                    pointer.float()
                    - torch.stack([target.pointer() for target in targets]).to(self.device)
                ).abs()
                * mask
            ).sum(),
            float(positive.sum()),
            float(mask.sum()),
        )

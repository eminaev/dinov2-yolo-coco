from typing import final

import torch

from analog.coordinator import Coordinator
from analog.heads import Heads
from analog.prototypes import Prototypes
from analog.regions import Regions
from analog.representation import Representation
from analog.scenes import Scenes
from analog.targets import Targets


@final
class Detection:
    """
    Detection trains the background and pointer submodels by gradient descent on a
    frozen representation, then forms class prototypes from the features inside
    true boxes without any gradient, as the TAPe+ML paper describes its classifier.
    """

    def __init__(self, epochs: int, width: int, prototypes: Prototypes, device: str):
        self.epochs = epochs
        self.width = width
        self.prototypes = prototypes
        self.device = device

    def detector(self, representation: Representation, scenes: Scenes, batch: int) -> Coordinator:
        heads = self.__heads(representation, scenes, batch).eval()
        vectors = []
        labels = []
        with torch.no_grad():
            for images, boxes, _, _ in torch.utils.data.DataLoader(
                scenes, batch, num_workers=8, collate_fn=scenes.collated
            ):
                grid = self.__grid(representation, images)
                vectors.append(
                    Regions(grid, images.shape[-1] / grid.shape[-1]).vectors(
                        [box[:, 1:] for box in boxes]
                    )
                )
                labels.append(torch.cat([box[:, 0] for box in boxes]).long())
        return Coordinator(
            representation,
            heads,
            self.prototypes.classifier(
                torch.cat(vectors)[:, :, None, None], torch.cat(labels).to(self.device)
            ),
            self.device,
        )

    def __heads(self, representation: Representation, scenes: Scenes, batch: int) -> Heads:
        heads = Heads(representation.depth(), self.width).to(self.device)
        loader = torch.utils.data.DataLoader(
            scenes, batch, shuffle=True, num_workers=8, collate_fn=scenes.collated
        )
        optimizer = torch.optim.AdamW(heads.parameters(), lr=2e-3, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 2e-3, total_steps=self.epochs * len(loader), pct_start=0.1
        )
        for _ in range(self.epochs):
            for images, boxes, _, _ in loader:
                grid = self.__grid(representation, images)
                targets = [
                    Targets(box, grid.shape[-1], images.shape[-1] / grid.shape[-1]) for box in boxes
                ]
                heat, pointer = heads(grid)
                optimizer.zero_grad()
                (
                    self.__focal(
                        heat.float(),
                        torch.stack([target.heat() for target in targets])[:, None].to(self.device),
                    )
                    + self.__distance(
                        pointer.float(),
                        torch.stack([target.pointer() for target in targets]).to(self.device),
                        torch.stack([target.mask() for target in targets])[:, None].to(self.device),
                    )
                ).backward()
                optimizer.step()
                schedule.step()
        return heads

    def __grid(self, representation: Representation, images: torch.Tensor) -> torch.Tensor:
        with (
            torch.no_grad(),
            torch.autocast("cuda", torch.bfloat16, self.device.startswith("cuda")),
        ):
            return representation.grid(images.to(self.device).float() / 255).float()

    def __focal(self, logits: torch.Tensor, heat: torch.Tensor) -> torch.Tensor:
        chance = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
        positive = heat.eq(1).float()
        return -(
            positive * (1 - chance) ** 2 * chance.log()
            + (1 - positive) * (1 - heat) ** 4 * chance**2 * (1 - chance).log()
        ).sum() / positive.sum().clamp(min=1)

    def __distance(
        self, pointer: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        return ((pointer - target).abs() * mask).sum() / mask.sum().clamp(min=1)

from typing import final

import torch
import torch.nn.functional as fn

from analog.assignment import Assignment
from analog.core import Core
from analog.cover import Cover
from analog.gated import Gated
from analog.lattice import Lattice
from analog.prototypes import Prototypes
from analog.pyramid import Pyramid
from analog.regions import Regions
from analog.scenes import Scenes
from analog.stage import Stage
from analog.targets import Targets
from analog.views import Views


@final
class Tuition:
    """
    Tuition teaches the stages of every pyramid level with one shared loss, as
    TAPe+ML v3 trains its submodels jointly, and then, without any gradient,
    chooses the background thresholds that keep 99% of object cells and forms three
    layers of class prototypes from the features of true boxes.
    """

    def __init__(
        self, epochs: int, stages: torch.nn.ModuleList, prototypes: Prototypes, device: str
    ):
        self.epochs = epochs
        self.stages = stages
        self.prototypes = prototypes
        self.device = device

    def detector(self, pyramid: Pyramid, scenes: Scenes, batch: int) -> Core:
        stages = self.__trained(pyramid, scenes, batch).eval()
        verdicts = {}
        vectors = [[], [], []]
        labels = []
        with torch.no_grad():
            for images, boxes, _, _ in torch.utils.data.DataLoader(
                scenes, batch, num_workers=8, collate_fn=scenes.collated
            ):
                grids = self.__grids(pyramid, images)
                strides = tuple(images.shape[-1] / grid.shape[-1] for grid in grids)
                for level, (stage, grid) in enumerate(zip(stages, grids, strict=True)):
                    cover = torch.stack(
                        [Cover(box, grid.shape[-1], strides[level]).mask() for box in boxes]
                    ).to(self.device)
                    for layer, verdict in enumerate(torch.sigmoid(stage(grid)[0].float()[:, :, 0])):
                        verdicts.setdefault((level, layer), []).append(verdict[cover].cpu())
                    chosen = [Assignment(box, strides, 8).boxes(level) for box in boxes]
                    labels.append(torch.cat([box[:, 0] for box in chosen]).long())
                    for index, view in enumerate(
                        zip(*[Views(box[:, 1:]).boxes() for box in chosen], strict=True)
                    ):
                        vectors[index].append(Regions(grid, strides[level]).vectors(list(view)))
        return Core(
            pyramid,
            torch.nn.ModuleList(
                [
                    Gated(
                        stage,
                        torch.tensor(
                            [
                                self.__threshold(torch.cat(verdicts[(level, layer)]))
                                for chosen, layer in sorted(verdicts)
                                if chosen == level
                            ],
                            device=self.device,
                        ),
                    )
                    for level, stage in enumerate(stages)
                ]
            ),
            [
                self.prototypes.classifier(
                    torch.cat(vector)[:, :, None, None], torch.cat(labels).to(self.device)
                )
                for vector in vectors
            ],
            self.device,
        )

    def __trained(self, pyramid: Pyramid, scenes: Scenes, batch: int) -> torch.nn.ModuleList:
        stages = self.stages.to(self.device).train()
        loader = torch.utils.data.DataLoader(
            scenes, batch, shuffle=True, num_workers=8, collate_fn=scenes.collated
        )
        optimizer = torch.optim.AdamW(stages.parameters(), lr=3e-4, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 3e-4, total_steps=self.epochs * len(loader), pct_start=0.34
        )
        for _ in range(self.epochs):
            for images, boxes, _, _ in loader:
                grids = self.__grids(pyramid, images)
                strides = tuple(images.shape[-1] / grid.shape[-1] for grid in grids)
                optimizer.zero_grad()
                sum(
                    self.__loss(stage, grid, boxes, strides, level)
                    for level, (stage, grid) in enumerate(zip(stages, grids, strict=True))
                ).backward()
                optimizer.step()
                schedule.step()
        return stages

    def __grids(self, pyramid: Pyramid, images: torch.Tensor) -> list[torch.Tensor]:
        with (
            torch.no_grad(),
            torch.autocast("cuda", torch.bfloat16, self.device.startswith("cuda")),
        ):
            return [grid.float() for grid in pyramid.grids(images.to(self.device).float() / 255)]

    def __loss(
        self,
        stage: Stage,
        grid: torch.Tensor,
        boxes: list[torch.Tensor],
        strides: tuple[float, ...],
        level: int,
    ) -> torch.Tensor:
        targets = [
            Targets(Assignment(box, strides, 8).boxes(level), grid.shape[-1], strides[level])
            for box in boxes
        ]
        verdicts, logits, pointer = stage(grid)
        heat = torch.stack([target.heat() for target in targets])[:, None].to(self.device)
        mask = torch.stack([target.mask() for target in targets]).to(self.device)
        truth = torch.stack([target.pointer() for target in targets]).to(self.device)
        chance = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
        positive = heat.eq(1).float()
        return (
            -(
                positive * (1 - chance) ** 2 * chance.log()
                + (1 - positive) * (1 - heat) ** 4 * chance**2 * (1 - chance).log()
            ).sum()
            / max(1.0, float(positive.sum()))
            + ((pointer.float() - truth).abs() * mask[:, None]).sum() / max(1.0, float(mask.sum()))
            + self.__background(
                verdicts.float()[:, :, 0],
                torch.stack(
                    [Cover(box, grid.shape[-1], strides[level]).mask() for box in boxes]
                ).to(self.device),
            )
            + self.__refinement(stage, grid, pointer.float(), targets, strides[level])
        )

    def __background(self, verdicts: torch.Tensor, cover: torch.Tensor) -> torch.Tensor:
        reached = torch.ones_like(cover)
        terms = []
        for verdict in verdicts:
            negative = (~cover & reached).flatten()
            picked = torch.zeros_like(negative)
            picked[
                torch.rand(negative.shape[0], device=negative.device)
                .masked_fill(~negative, -1.0)
                .topk(min(max(2 * int((cover & reached).sum()), 1), int(negative.sum())))
                .indices
            ] = True
            selected = (cover & reached) | picked.view_as(cover)
            terms.append(
                fn.binary_cross_entropy_with_logits(verdict[selected], cover[selected].float())
            )
            reached = reached & (
                torch.sigmoid(verdict.detach())
                >= self.__threshold(torch.sigmoid(verdict.detach())[cover & reached])
            )
        return sum(terms) / len(terms)

    def __refinement(
        self,
        stage: Stage,
        grid: torch.Tensor,
        pointer: torch.Tensor,
        targets: list[Targets],
        stride: float,
    ) -> torch.Tensor:
        owners, rows, columns = (
            torch.stack([target.mask() for target in targets])
            .to(self.device)
            .nonzero(as_tuple=True)
        )
        cells = rows * grid.shape[3] + columns
        goals = Lattice(
            torch.stack([target.pointer() for target in targets]).to(self.device), stride
        ).boxes()[owners, cells]
        scale = (goals[:, 2:] - goals[:, :2]).clamp(min=1.0).repeat(1, 2)
        return (
            (
                (
                    stage.refined(
                        grid,
                        Lattice(pointer.detach(), stride).boxes()[owners, cells],
                        owners,
                        stride,
                    )
                    - goals
                ).abs()
                / scale
            )
            .sum(1)
            .mean()
            if owners.numel()
            else pointer.sum() * 0
        )

    def __threshold(self, verdicts: torch.Tensor) -> float:
        return (
            float(verdicts.flatten().kthvalue(max(1, int(verdicts.numel() * 0.01))).values)
            if verdicts.numel()
            else 0.0
        )

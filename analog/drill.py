from typing import final

import torch
from ultralytics.utils.loss import v8DetectionLoss

from analog.ladder import Ladder
from analog.mosaic import Mosaic
from analog.rooted import Rooted
from analog.representation import Representation
from analog.rig import Rig
from analog.scenes import Scenes
from analog.sight import Sight
from analog.thawed import Thawed
from analog.varied import Varied


@final
class Drill:
    """
    Drill teaches a ladder and a YOLO detection head on top of a frozen
    representation with the YOLO loss itself: task-aligned assignment of several
    cells to every object, complete IoU and distribution focal terms for boxes,
    and binary cross-entropy for classes.
    """

    def __init__(
        self, epochs: int, ladder: Ladder | Rooted | Thawed, head: torch.nn.Module, device: str
    ):
        self.epochs = epochs
        self.ladder = ladder
        self.head = head
        self.device = device

    def detector(
        self, representation: Representation, scenes: Scenes | Varied | Mosaic, batch: int
    ) -> Sight:
        self.ladder.to(self.device).train()
        self.head.to(self.device).train()
        criterion = v8DetectionLoss(Rig(self.head))
        loader = torch.utils.data.DataLoader(
            scenes, batch, shuffle=True, num_workers=16, collate_fn=scenes.collated
        )
        groups = [*self.ladder.groups(1e-3), {"params": list(self.head.parameters()), "lr": 1e-3}]
        parameters = [parameter for group in groups for parameter in group["params"]]
        optimizer = torch.optim.AdamW(groups, weight_decay=5e-4)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            [group["lr"] for group in groups],
            total_steps=self.epochs * len(loader),
            pct_start=0.1,
        )
        for _ in range(self.epochs):
            for images, boxes, _, _ in loader:
                pictures = images.to(self.device).float() / 255
                with (
                    torch.no_grad(),
                    torch.autocast("cuda", torch.bfloat16, self.device.startswith("cuda")),
                ):
                    grid = representation.grid(pictures)
                optimizer.zero_grad()
                criterion(
                    self.head(self.ladder(grid.float(), pictures)),
                    {
                        "batch_idx": torch.cat(
                            [torch.full((len(box),), index) for index, box in enumerate(boxes)]
                        ),
                        "cls": torch.cat([box[:, 0] for box in boxes]),
                        "bboxes": torch.cat(
                            [
                                torch.cat(
                                    [(box[:, 1:3] + box[:, 3:5]) / 2, box[:, 3:5] - box[:, 1:3]], 1
                                )
                                for box in boxes
                            ]
                        )
                        / images.shape[-1],
                    },
                )[0].sum().backward()
                torch.nn.utils.clip_grad_norm_(parameters, 10.0)
                optimizer.step()
                schedule.step()
        return Sight(representation, self.ladder, self.head, self.device)

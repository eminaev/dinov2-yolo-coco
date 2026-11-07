from pathlib import Path
from typing import final

import torch
from ultralytics.utils.nms import non_max_suppression

from analog.ladder import Ladder
from analog.rooted import Rooted
from analog.representation import Representation
from analog.thawed import Thawed


@final
class Sight:
    """
    Sight is a detector made of a frozen representation, a ladder that turns its
    grid into a pyramid, and a YOLO detection head, whose overlapping answers are
    suppressed exactly as YOLO validation does.
    """

    def __init__(
        self,
        representation: Representation,
        ladder: Ladder | Rooted | Thawed,
        head: torch.nn.Module,
        device: str,
    ):
        self.representation = representation
        self.ladder = ladder
        self.head = head
        self.device = device

    def size(self) -> int:
        return sum(parameter.numel() for parameter in self.ladder.parameters()) + sum(
            parameter.numel() for parameter in self.head.parameters()
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"ladder": self.ladder, "head": self.head}, path)

    def detections(self, images: torch.Tensor) -> list[torch.Tensor]:
        self.ladder.to(self.device).eval()
        self.head.to(self.device).eval()
        pictures = images.to(self.device).float() / 255
        with torch.no_grad():
            with torch.autocast("cuda", torch.bfloat16, self.device.startswith("cuda")):
                grid = self.representation.grid(pictures)
            return non_max_suppression(
                self.head(self.ladder(grid.float(), pictures))[0], 0.001, 0.7, max_det=300
            )

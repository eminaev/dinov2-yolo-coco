from functools import cached_property
from pathlib import Path
from typing import final

import torch
from PIL import Image

from analog.letterbox import Letterbox


@final
class Scenes(torch.utils.data.Dataset):
    """
    Scenes are the pictures of one dataset part stored in the YOLO folder layout,
    letterboxed into squares together with their labelled boxes expressed in
    square pixels, the scale back to original pixels, and the image identifier.
    """

    def __init__(self, root: Path, part: str, side: int):
        self.root = root
        self.part = part
        self.side = side

    def __len__(self) -> int:
        return len(self.__pictures)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, float, int]:
        path = self.__pictures[index]
        label = self.root / "labels" / self.part / f"{path.stem}.txt"
        with Image.open(path) as picture:
            scale = Letterbox(self.side).scale(picture)
            rows = torch.tensor(
                [
                    [float(value) for value in line.split()]
                    for line in (label.read_text().splitlines() if label.exists() else [])
                    if line.strip()
                ]
            ).view(-1, 5)
            return (
                Letterbox(self.side).image(picture),
                torch.stack(
                    [
                        rows[:, 0],
                        (rows[:, 1] - rows[:, 3] / 2) * picture.width * scale,
                        (rows[:, 2] - rows[:, 4] / 2) * picture.height * scale,
                        (rows[:, 1] + rows[:, 3] / 2) * picture.width * scale,
                        (rows[:, 2] + rows[:, 4] / 2) * picture.height * scale,
                    ],
                    1,
                ),
                scale,
                int(path.stem),
            )

    def collated(
        self, batch: list[tuple[torch.Tensor, torch.Tensor, float, int]]
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        return (
            torch.stack([item[0] for item in batch]),
            [item[1] for item in batch],
            torch.tensor([item[2] for item in batch]),
            torch.tensor([item[3] for item in batch]),
        )

    @cached_property
    def __pictures(self) -> list[Path]:
        return sorted(
            path for path in (self.root / "images" / self.part).iterdir() if path.is_file()
        )

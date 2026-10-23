import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import final

import numpy
import torch
from PIL import Image


@final
class Imagenette:
    """
    Imagenette is one part of the ten-class ImageNet subset stored on disk as one
    folder per class, thinned to a reproducible fraction of every class and
    center-cropped into squares.
    """

    def __init__(self, root: Path, part: str, fraction: float, seed: int, side: int):
        self.root = root
        self.part = part
        self.fraction = fraction
        self.seed = seed
        self.side = side

    def labels(self) -> torch.Tensor:
        return torch.tensor([label for _, label in self.__entries()])

    def images(self) -> torch.Tensor:
        with ThreadPoolExecutor(16) as pool:
            return torch.stack(
                list(pool.map(self.__square, [path for path, _ in self.__entries()]))
            )

    def __entries(self) -> list[tuple[Path, int]]:
        shuffle = random.Random(self.seed)
        return [
            (path, label)
            for label, folder in enumerate(
                sorted(p for p in (self.root / self.part).iterdir() if p.is_dir())
            )
            for files in [sorted(folder.iterdir())]
            for path in sorted(shuffle.sample(files, max(1, round(len(files) * self.fraction))))
        ]

    def __square(self, path: Path) -> torch.Tensor:
        with Image.open(path) as image:
            picture = image.convert("RGB")
            ratio = self.side / min(picture.size)
            picture = picture.resize(
                (
                    max(self.side, round(picture.width * ratio)),
                    max(self.side, round(picture.height * ratio)),
                ),
                Image.BILINEAR,
            )
            left = (picture.width - self.side) // 2
            top = (picture.height - self.side) // 2
            return torch.from_numpy(
                numpy.asarray(picture.crop((left, top, left + self.side, top + self.side))).copy()
            ).permute(2, 0, 1)

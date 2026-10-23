from pathlib import Path

import numpy
import torch
from hamcrest import assert_that, equal_to
from PIL import Image

from analog.imagenette import Imagenette


def picture(path: Path, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(numpy.random.randint(0, 256, (height, width, 3), dtype=numpy.uint8)).save(path)


def test_imagenette_thins_every_class_to_fraction(tmp_path):
    for index in range(10):
        picture(tmp_path / "val" / "n01" / f"a{index}.jpg", 40, 30)
    for index in range(20):
        picture(tmp_path / "val" / "n02" / f"b{index}.jpg", 30, 50)
    assert_that(
        torch.bincount(Imagenette(tmp_path, "val", 0.3, 5, 16).labels()).tolist(),
        equal_to([3, 6]),
        "Imagenette did not keep the same fraction of every class",
    )


def test_imagenette_crops_images_into_squares(tmp_path):
    picture(tmp_path / "train" / "n07" / "x.jpg", 61, 37)
    picture(tmp_path / "train" / "n09" / "y.jpg", 29, 83)
    assert_that(
        tuple(Imagenette(tmp_path, "train", 1.0, 2, 24).images().shape),
        equal_to((2, 3, 24, 24)),
        "Imagenette did not crop images into squares of the requested side",
    )

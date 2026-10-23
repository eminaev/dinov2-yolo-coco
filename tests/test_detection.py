import json
import random

import numpy
import torch
from hamcrest import assert_that, greater_than
from PIL import Image

from analog.detection import Detection
from analog.evaluation import Evaluation
from analog.prototypes import Prototypes
from analog.relations import Relations
from analog.scenes import Scenes
from analog.strata import Strata


def squares(tmp_path, count: int, seed: int) -> None:
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    shuffle = random.Random(seed)
    annotations = []
    for index in range(1, count + 1):
        canvas = numpy.random.default_rng(index).integers(0, 40, (64, 64, 3), dtype=numpy.uint8)
        side = shuffle.randint(14, 26)
        left = shuffle.randint(0, 64 - side)
        top = shuffle.randint(0, 64 - side)
        kind = index % 2
        canvas[top : top + side, left : left + side] = (220, 30, 30) if kind == 0 else (30, 30, 220)
        Image.fromarray(canvas).save(tmp_path / "images" / "val" / f"{index:012d}.png")
        (tmp_path / "labels" / "val" / f"{index:012d}.txt").write_text(
            f"{kind} {(left + side / 2) / 64} {(top + side / 2) / 64} {side / 64} {side / 64}"
        )
        annotations.append(
            {
                "id": index,
                "image_id": index,
                "category_id": kind,
                "bbox": [left, top, side, side],
                "area": side * side,
                "iscrowd": 0,
            }
        )
    (tmp_path / "val.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": index, "width": 64, "height": 64} for index in range(1, count + 1)
                ],
                "annotations": annotations,
                "categories": [{"id": 0, "name": "red"}, {"id": 1, "name": "blue"}],
            }
        )
    )


def test_detection_learns_to_find_coloured_squares(tmp_path):
    squares(tmp_path, 32, int(torch.randint(0, 1000, (1,))))
    torch.manual_seed(3)
    assert_that(
        Evaluation(
            Detection(60, 16, Prototypes(1, 5, 2), "cpu").detector(
                Strata(Relations(4, (1.0, 2.0), 4), (1, 2)), Scenes(tmp_path, "val", 64), 8
            ),
            Scenes(tmp_path, "val", 64),
            tmp_path / "val.json",
            8,
        ).precision()[1],
        greater_than(0.5),
        "Detection failed to learn where coloured squares are",
    )

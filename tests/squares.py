import json
import random

import numpy
from PIL import Image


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

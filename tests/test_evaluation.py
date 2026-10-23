import json

import numpy
import torch
from hamcrest import assert_that, close_to
from PIL import Image

from analog.evaluation import Evaluation
from analog.scenes import Scenes


class Oracle:
    """Oracle answers with the true boxes of a scene it was told in advance"""

    def __init__(self, answers: list[torch.Tensor]):
        self.answers = answers

    def detections(self, images: torch.Tensor) -> list[torch.Tensor]:
        return self.answers


def scene(tmp_path) -> None:
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    Image.fromarray(numpy.zeros((100, 200, 3), dtype=numpy.uint8)).save(
        tmp_path / "images" / "val" / "000000000011.jpg"
    )
    (tmp_path / "val.json").write_text(
        json.dumps(
            {
                "images": [{"id": 11, "width": 200, "height": 100}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 11,
                        "category_id": 3,
                        "bbox": [80.0, 30.0, 40.0, 40.0],
                        "area": 1600.0,
                        "iscrowd": 0,
                    }
                ],
                "categories": [{"id": index, "name": str(index)} for index in range(5)],
            }
        )
    )


def test_evaluation_rewards_perfect_detector(tmp_path):
    scene(tmp_path)
    assert_that(
        Evaluation(
            Oracle([torch.tensor([[40.0, 15.0, 60.0, 35.0, 0.9, 3.0]])]),
            Scenes(tmp_path, "val", 100),
            tmp_path / "val.json",
            4,
        ).precision()[0],
        close_to(1.0, 1e-6),
        "Evaluation did not reward a detector that finds the only object exactly",
    )


def test_evaluation_punishes_wrong_class(tmp_path):
    scene(tmp_path)
    assert_that(
        Evaluation(
            Oracle([torch.tensor([[40.0, 15.0, 60.0, 35.0, 0.9, 2.0]])]),
            Scenes(tmp_path, "val", 100),
            tmp_path / "val.json",
            4,
        ).precision()[1],
        close_to(0.0, 1e-6),
        "Evaluation rewarded a detector that names the wrong class",
    )

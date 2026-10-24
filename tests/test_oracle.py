import numpy
import torch
from hamcrest import assert_that, close_to
from PIL import Image

from analog.oracle import Oracle
from analog.scenes import Scenes


class HalfRight:
    """HalfRight pretends to be a core that names every second perfect box wrongly"""

    def classified(
        self, images: torch.Tensor, boxes: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        truth = torch.cat([box[:, 0] for box in boxes]).long()
        return truth, torch.where(torch.arange(truth.shape[0]) % 2 == 0, truth, truth + 1)


def test_oracle_measures_share_of_correctly_named_perfect_boxes(tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    for index in range(1, 5):
        Image.fromarray(
            numpy.random.default_rng(index).integers(0, 255, (32, 32, 3), dtype=numpy.uint8)
        ).save(tmp_path / "images" / "val" / f"{index:012d}.png")
        (tmp_path / "labels" / "val" / f"{index:012d}.txt").write_text("3 0.5 0.5 0.2 0.2\n")
    assert_that(
        Oracle(HalfRight(), Scenes(tmp_path, "val", 32), 4).accuracy(),
        close_to(0.5, 1e-9),
        "Oracle did not measure the share of correctly named perfect boxes",
    )

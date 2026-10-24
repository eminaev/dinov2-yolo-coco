import torch
from hamcrest import assert_that, equal_to

from analog.stage import Stage


def test_stage_points_from_every_cell():
    assert_that(
        tuple(Stage(5, 4, 2)(torch.rand(3, 5, 6, 7))[2].shape),
        equal_to((3, 4, 6, 7)),
        "Stage did not point to a box from every cell",
    )

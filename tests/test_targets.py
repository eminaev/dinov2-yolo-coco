import math

import torch
from hamcrest import assert_that, close_to, equal_to

from analog.targets import Targets


def test_targets_peak_at_object_center():
    assert_that(
        float(Targets(torch.tensor([[4.0, 40.0, 24.0, 72.0, 56.0]]), 16, 8).heat()[5, 7]),
        close_to(1.0, 1e-6),
        "Targets did not put the heat peak into the cell of the object center",
    )


def test_targets_encode_size_in_cells_as_logarithm():
    assert_that(
        float(Targets(torch.tensor([[0.0, 10.0, 10.0, 42.0, 26.0]]), 8, 8).pointer()[2, 2, 3]),
        close_to(math.log(4.0), 1e-6),
        "Targets did not encode the box width as a logarithm of cells",
    )


def test_targets_encode_center_offset_inside_cell():
    assert_that(
        float(Targets(torch.tensor([[0.0, 10.0, 10.0, 42.0, 26.0]]), 8, 8).pointer()[1, 2, 3]),
        close_to(0.25, 1e-6),
        "Targets did not encode the vertical offset of the center inside its cell",
    )


def test_targets_mark_every_object_center():
    assert_that(
        int(
            Targets(
                torch.tensor([[1.0, 0.0, 0.0, 16.0, 16.0], [2.0, 30.0, 30.0, 60.0, 50.0]]), 8, 8
            )
            .mask()
            .sum()
        ),
        equal_to(2),
        "Targets did not mark the center cell of every object",
    )


def test_targets_stay_empty_without_objects():
    assert_that(
        float(Targets(torch.zeros(0, 5), 6, 8).heat().sum()),
        equal_to(0.0),
        "Targets produced heat for an empty scene",
    )

import torch
from hamcrest import assert_that, equal_to

from analog.cover import Cover


def test_cover_marks_cells_under_box():
    assert_that(
        int(Cover(torch.tensor([[3.0, 9.0, 1.0, 31.0, 18.0]]), 6, 10.0).mask().sum()),
        equal_to(8),
        "Cover did not mark exactly the cells under the box",
    )


def test_cover_marks_cell_of_tiny_box():
    assert_that(
        bool(Cover(torch.tensor([[0.0, 41.0, 22.0, 42.0, 23.0]]), 6, 10.0).mask()[2, 4]),
        equal_to(True),
        "Cover did not mark the cell holding a tiny box",
    )

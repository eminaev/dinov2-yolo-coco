import torch
from hamcrest import assert_that, equal_to

from analog.refinement import Refinement


def test_refinement_starts_by_keeping_boxes():
    boxes = torch.tensor([[3.0, 4.0, 20.0, 30.0], [10.0, 12.0, 40.0, 33.0]])
    assert_that(
        torch.allclose(
            Refinement(5, 4, 3)(torch.rand(2, 5, 6, 6), boxes, torch.tensor([1, 0]), 8.0), boxes
        ),
        equal_to(True),
        "Refinement moved boxes before it learned anything",
    )

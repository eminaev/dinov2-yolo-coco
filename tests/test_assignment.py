import torch
from hamcrest import assert_that, equal_to

from analog.assignment import Assignment


def test_assignment_sends_each_object_to_level_of_its_size():
    assert_that(
        Assignment(
            torch.tensor(
                [
                    [0.0, 10.0, 10.0, 74.0, 50.0],
                    [5.0, 0.0, 0.0, 20.0, 12.0],
                    [9.0, 0.0, 0.0, 400.0, 300.0],
                ]
            ),
            (8.0, 16.0, 32.0),
            4,
        )
        .levels()
        .tolist(),
        equal_to([1, 0, 2]),
        "Assignment sent an object to a level that does not fit its size",
    )


def test_assignment_selects_boxes_of_one_level():
    assert_that(
        Assignment(
            torch.tensor([[1.0, 0.0, 0.0, 60.0, 60.0], [2.0, 0.0, 0.0, 6.0, 6.0]]), (4.0, 16.0), 3
        )
        .boxes(0)[:, 0]
        .tolist(),
        equal_to([2.0]),
        "Assignment mixed boxes of another level into the selection",
    )

import torch
from hamcrest import assert_that, equal_to

from analog.ladder import Ladder


def test_ladder_doubles_keeps_and_halves_grid():
    assert_that(
        [
            step.shape[-1]
            for step in Ladder(7, 5)(torch.rand(2, 7, 12, 12), torch.rand(2, 3, 168, 168))
        ],
        equal_to([24, 12, 6]),
        "Ladder did not double, keep and halve the grid",
    )


def test_ladder_gives_every_step_requested_width():
    assert_that(
        [
            step.shape[1]
            for step in Ladder(9, 13)(torch.rand(1, 9, 8, 8), torch.rand(1, 3, 112, 112))
        ],
        equal_to([13, 13, 13]),
        "Ladder did not give every step the requested width",
    )


def test_ladder_learns_at_given_rate():
    assert_that(
        Ladder(4, 3).groups(0.0071)[0]["lr"],
        equal_to(0.0071),
        "Ladder did not learn at the given rate",
    )

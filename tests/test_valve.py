import torch
from hamcrest import assert_that, equal_to

from analog.valve import Valve


def test_valve_starts_closed():
    assert_that(
        float(Valve(7, 4)(torch.rand(2, 7, 5, 5)).abs().max()),
        equal_to(0.0),
        "Valve let something through before training opened it",
    )

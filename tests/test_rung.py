import torch
from hamcrest import assert_that, equal_to

from analog.rung import Rung


def test_rung_projects_entry_onto_requested_width():
    assert_that(
        tuple(Rung(torch.nn.MaxPool2d(2), 6, 10)(torch.rand(3, 6, 14, 14)).shape),
        equal_to((3, 10, 7, 7)),
        "Rung did not project its entry onto the requested width",
    )

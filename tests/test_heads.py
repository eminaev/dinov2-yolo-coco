import torch
from hamcrest import assert_that, equal_to

from analog.heads import Heads


def test_heads_produce_one_heat_channel():
    assert_that(
        tuple(Heads(13, 8)(torch.rand(2, 13, 9, 7))[0].shape),
        equal_to((2, 1, 9, 7)),
        "Heads did not produce one heat channel per cell",
    )


def test_heads_produce_four_pointer_channels():
    assert_that(
        tuple(Heads(5, 6)(torch.rand(3, 5, 4, 4))[1].shape),
        equal_to((3, 4, 4, 4)),
        "Heads did not produce four pointer channels per cell",
    )

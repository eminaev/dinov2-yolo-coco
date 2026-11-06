import torch
from hamcrest import assert_that, equal_to

from analog.stem import Stem


def test_stem_quarters_picture_into_requested_width():
    assert_that(
        tuple(Stem(24)(torch.rand(2, 3, 52, 52)).shape),
        equal_to((2, 24, 13, 13)),
        "Stem did not quarter the picture into the requested width",
    )

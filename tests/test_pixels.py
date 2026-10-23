import torch
from hamcrest import assert_that, equal_to

from analog.pixels import Pixels


def test_pixels_keep_image_intact():
    image = torch.rand(2, 3, 17, 23)
    assert_that(
        bool(torch.equal(Pixels().grid(image), image)),
        equal_to(True),
        "Pixels altered the image they should pass through",
    )


def test_pixels_report_three_channels():
    assert_that(Pixels().depth(), equal_to(3), "Pixels did not report three colour channels")

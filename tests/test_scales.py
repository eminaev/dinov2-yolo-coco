import torch
from hamcrest import assert_that, equal_to

from analog.pixels import Pixels
from analog.scales import Scales


def test_scales_encode_image_at_every_side():
    assert_that(
        [grid.shape[-1] for grid in Scales(Pixels(), (12, 40)).grids(torch.rand(2, 3, 20, 20))],
        equal_to([12, 40]),
        "Scales did not encode the image at every requested side",
    )


def test_scales_keep_untouched_side_intact():
    image = torch.rand(1, 3, 16, 16)
    assert_that(
        bool(torch.allclose(Scales(Pixels(), (16,)).grids(image)[0], image, atol=1e-6)),
        equal_to(True),
        "Scales altered an image whose side already matches",
    )

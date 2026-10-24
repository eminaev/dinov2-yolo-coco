import torch
from hamcrest import assert_that, equal_to

from analog.decoded import Decoded
from analog.fractal import Fractal
from analog.relations import Relations
from analog.strata import Strata


def test_decoded_shows_pyramid_only_fractal_image():
    images = torch.rand(2, 3, 32, 32)
    pyramid = Strata(Relations(4, (1.0,), 2), (1,))
    assert_that(
        torch.allclose(
            Decoded(pyramid, Fractal(8, 4, 3, 10**7)).grids(images)[0],
            pyramid.grids(Fractal(8, 4, 3, 10**7).image(images))[0],
        ),
        equal_to(True),
        "Decoded let the pyramid see something other than the fractal image",
    )

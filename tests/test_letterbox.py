import numpy
from hamcrest import assert_that, close_to, equal_to
from PIL import Image

from analog.letterbox import Letterbox


def test_letterbox_fits_longer_side_into_square():
    picture = Image.fromarray(numpy.random.randint(0, 256, (37, 91, 3), dtype=numpy.uint8))
    assert_that(
        tuple(Letterbox(64).image(picture).shape),
        equal_to((3, 64, 64)),
        "Letterbox did not produce a square of the requested side",
    )


def test_letterbox_pads_below_wide_picture_with_gray():
    picture = Image.fromarray(numpy.zeros((20, 80, 3), dtype=numpy.uint8))
    assert_that(
        Letterbox(40).image(picture)[:, 30:, :].unique().tolist(),
        equal_to([114]),
        "Letterbox did not fill the area below a wide picture with gray",
    )


def test_letterbox_reports_scale_of_longer_side():
    picture = Image.fromarray(numpy.zeros((150, 60, 3), dtype=numpy.uint8))
    assert_that(
        Letterbox(96).scale(picture),
        close_to(0.64, 1e-9),
        "Letterbox reported a scale that does not match the longer side",
    )

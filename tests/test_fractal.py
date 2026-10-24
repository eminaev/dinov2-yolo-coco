import torch
from hamcrest import assert_that, equal_to, less_than

from analog.fractal import Fractal


def test_fractal_keeps_image_shape():
    assert_that(
        tuple(Fractal(8, 4, 3, 10**7).image(torch.rand(2, 3, 64, 64)).shape),
        equal_to((2, 3, 64, 64)),
        "Fractal changed the shape of the image",
    )


def test_fractal_restores_image_made_of_flat_range_blocks():
    torch.manual_seed(int(torch.randint(0, 1000, (1,))))
    image = torch.rand(1, 3, 8, 8).repeat_interleave(5, 2).repeat_interleave(5, 3)
    assert_that(
        float((Fractal(8, 4, 4, 10**7).image(image) - image).abs().max()),
        less_than(1e-4),
        "Fractal did not restore an image made of flat range blocks",
    )


def test_fractal_moves_image_toward_original_with_more_rounds():
    torch.manual_seed(int(torch.randint(0, 1000, (1,))))
    image = torch.nn.functional.avg_pool2d(torch.rand(1, 3, 64, 64), 5, 1, 2)
    assert_that(
        float((Fractal(8, 4, 12, 10**7).image(image) - image).abs().mean()),
        less_than(float((Fractal(8, 4, 1, 10**7).image(image) - image).abs().mean())),
        "Fractal did not approach the original as decoding rounds grew",
    )


def test_fractal_refuses_image_that_grid_cannot_split():
    try:
        Fractal(8, 4, 2, 10**7).image(torch.rand(1, 3, 36, 36))
        refused = False
    except ValueError:
        refused = True
    assert_that(refused, equal_to(True), "Fractal accepted an image its grids cannot split")


def test_fractal_restores_image_equally_well_whatever_memory_budget():
    torch.manual_seed(int(torch.randint(0, 1000, (1,))))
    image = torch.rand(2, 3, 48, 48)
    assert_that(
        abs(
            float((Fractal(12, 6, 3, 777).image(image) - image).abs().mean())
            - float((Fractal(12, 6, 3, 10**8).image(image) - image).abs().mean())
        ),
        less_than(1e-4),
        "Fractal restored the image worse or better when its memory budget changed",
    )

import torch
from hamcrest import assert_that, equal_to

from analog.background import Background


def test_background_gives_verdict_of_every_layer_for_every_cell():
    assert_that(
        tuple(Background(6, 4, 3)(torch.rand(2, 6, 5, 7)).shape),
        equal_to((3, 2, 1, 5, 7)),
        "Background did not give one verdict per layer and cell",
    )


def test_background_lets_later_layer_hear_earlier_verdict():
    torch.manual_seed(11)
    background = Background(3, 4, 2).eval()
    torch.nn.init.constant_(background.layers[0][-1].bias, 9.0)
    first = background(torch.zeros(1, 3, 4, 4))[1]
    torch.nn.init.constant_(background.layers[0][-1].bias, -9.0)
    assert_that(
        torch.equal(first, background(torch.zeros(1, 3, 4, 4))[1]),
        equal_to(False),
        "Background second layer did not hear the verdict of the first",
    )

import torch
from hamcrest import assert_that, equal_to

from analog.views import Views


def test_views_show_box_center_and_surroundings():
    assert_that(
        [view.tolist() for view in Views(torch.tensor([[10.0, 20.0, 50.0, 40.0]])).boxes()],
        equal_to(
            [
                [[10.0, 20.0, 50.0, 40.0]],
                [[20.0, 25.0, 40.0, 35.0]],
                [[0.0, 15.0, 60.0, 45.0]],
            ]
        ),
        "Views did not show the box, its center and its surroundings",
    )

import torch
from hamcrest import assert_that, close_to

from analog.regions import Regions


def test_regions_average_features_inside_box():
    grid = torch.zeros(1, 2, 8, 8)
    grid[0, 1, 2:4, 4:8] = 6.0
    assert_that(
        float(Regions(grid, 4).vectors([torch.tensor([[16.0, 8.0, 32.0, 16.0]])])[0, 1]),
        close_to(6.0, 1e-4),
        "Regions did not average the features that lie inside the box",
    )

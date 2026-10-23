import torch
from hamcrest import assert_that, close_to, equal_to

from analog.pixels import Pixels
from analog.strata import Strata


def test_strata_coarsen_grid_by_every_factor():
    assert_that(
        [grid.shape[-1] for grid in Strata(Pixels(), (1, 2, 4)).grids(torch.rand(1, 3, 24, 24))],
        equal_to([24, 12, 6]),
        "Strata did not coarsen the grid by every factor",
    )


def test_strata_average_cells_into_coarser_level():
    image = torch.rand(1, 3, 8, 8)
    assert_that(
        float(Strata(Pixels(), (1, 2)).grids(image)[1][0, 2, 1, 3]),
        close_to(float(image[0, 2, 2:4, 6:8].mean()), 1e-6),
        "Strata did not average four cells into one coarser cell",
    )


def test_strata_keep_depth_of_representation():
    assert_that(
        Strata(Pixels(), (1, 3)).depth(),
        equal_to(3),
        "Strata changed the depth of the representation they coarsen",
    )

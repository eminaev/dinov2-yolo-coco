import math

import torch
from hamcrest import assert_that, equal_to

from analog.lattice import Lattice


def test_lattice_decodes_box_of_every_cell():
    pointer = torch.zeros(1, 4, 3, 5)
    pointer[0, :, 2, 4] = torch.tensor([0.5, 0.25, math.log(2.0), math.log(4.0)])
    assert_that(
        Lattice(pointer, 10.0).boxes()[0, 2 * 5 + 4].tolist(),
        equal_to([35.0, 2.5, 55.0, 42.5]),
        "Lattice did not decode the box that the cell points to",
    )

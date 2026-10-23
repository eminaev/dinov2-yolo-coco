import math

import torch
from hamcrest import assert_that, equal_to

from analog.peaks import Peaks


def test_peaks_decode_box_around_hottest_cell():
    heat = torch.full((1, 1, 6, 8), -9.0)
    heat[0, 0, 3, 5] = 4.0
    pointer = torch.zeros(1, 4, 6, 8)
    pointer[0, :, 3, 5] = torch.tensor([0.5, 0.5, math.log(2.0), math.log(4.0)])
    assert_that(
        [round(value, 3) for value in Peaks(heat, pointer, 8, 1).boxes()[0, 0].tolist()],
        equal_to([36.0, 12.0, 52.0, 44.0]),
        "Peaks decoded a wrong box around the hottest cell",
    )


def test_peaks_suppress_neighbours_of_local_maximum():
    heat = torch.full((1, 1, 5, 5), -9.0)
    heat[0, 0, 2, 2] = 3.0
    heat[0, 0, 2, 3] = 2.0
    heat[0, 0, 0, 0] = 1.0
    assert_that(
        [
            round(value, 3)
            for value in Peaks(heat, torch.zeros(1, 4, 5, 5), 4, 2).scores()[0].tolist()
        ],
        equal_to([round(1 / (1 + math.exp(-3.0)), 3), round(1 / (1 + math.exp(-1.0)), 3)]),
        "Peaks kept a cell that is not a local maximum",
    )

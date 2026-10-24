import torch
from hamcrest import assert_that, less_than

from analog.gated import Gated
from analog.stage import Stage


def test_gated_finds_nothing_in_rejected_background():
    assert_that(
        float(
            Gated(Stage(4, 3, 2).eval(), torch.tensor([0.2, 1.1]))
            .found(torch.rand(2, 4, 6, 6), 8.0, 5)[1]
            .max()
        ),
        less_than(1e-9),
        "Gated found objects where the background cascade rejected every cell",
    )

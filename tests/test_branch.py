import torch
from hamcrest import assert_that, close_to

from analog.branch import Branch


def test_branch_starts_from_given_bias():
    assert_that(
        float(Branch(7, 5, 2, -1.3).eval()(torch.zeros(1, 7, 3, 4))[0, 1, 2, 3]),
        close_to(-1.3, 1e-6),
        "Branch did not start from the given output bias",
    )

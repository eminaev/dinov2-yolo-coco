import torch
from hamcrest import assert_that, equal_to

from analog.foundation import Foundation


class FakeBackbone(torch.nn.Module):
    """FakeBackbone imitates a vision transformer that emits a known token sequence"""

    def __init__(self, tokens: torch.Tensor):
        super().__init__()
        self.tokens = tokens
        self.weight = torch.nn.Parameter(torch.zeros(7, 3))

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.tokens


def test_foundation_arranges_patch_tokens_into_grid():
    tokens = torch.rand(2, 13, 5)
    assert_that(
        bool(
            torch.equal(
                Foundation(FakeBackbone(tokens), 5, 14).grid(torch.rand(2, 3, 42, 56))[1, :, 2, 3],
                tokens[1, 12],
            )
        ),
        equal_to(True),
        "Foundation misplaced a patch token inside the grid",
    )


def test_foundation_drops_leading_class_token():
    tokens = torch.rand(1, 5, 3)
    assert_that(
        bool(
            torch.equal(
                Foundation(FakeBackbone(tokens), 3, 14).grid(torch.rand(1, 3, 28, 28))[0, :, 0, 0],
                tokens[0, 1],
            )
        ),
        equal_to(True),
        "Foundation mistook the class token for a patch token",
    )


def test_foundation_counts_frozen_backbone_parameters():
    assert_that(
        Foundation(FakeBackbone(torch.rand(1, 5, 9)), 9, 14).size(),
        equal_to(21),
        "Foundation did not count the parameters of its frozen backbone",
    )

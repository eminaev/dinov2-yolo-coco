import torch
from hamcrest import assert_that, equal_to

from analog.prototypes import Centroids


def test_centroids_score_owner_of_matching_prototype_highest():
    centroids = torch.nn.functional.normalize(torch.randn(6, 9), dim=1)
    assert_that(
        Centroids(centroids, torch.tensor([0, 0, 1, 1, 2, 2]), torch.zeros(9), torch.ones(9))
        .scores(centroids[3:4, :, None, None])
        .argmax(1)
        .tolist(),
        equal_to([1]),
        "Centroids did not score the owner of the matching prototype highest",
    )


def test_centroids_score_every_class():
    assert_that(
        tuple(
            Centroids(
                torch.randn(8, 3),
                torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
                torch.zeros(3),
                torch.ones(3),
            )
            .scores(torch.randn(5, 3, 1, 1))
            .shape
        ),
        equal_to((5, 4)),
        "Centroids did not score every class for every query",
    )


def test_centroids_score_under_mixed_precision():
    with torch.autocast("cpu", torch.bfloat16):
        assert_that(
            tuple(
                Centroids(
                    torch.randn(4, 6), torch.tensor([0, 1, 2, 2]), torch.zeros(6), torch.ones(6)
                )
                .scores(torch.randn(3, 6, 2, 2))
                .shape
            ),
            equal_to((3, 3)),
            "Centroids failed to score queries under mixed precision",
        )

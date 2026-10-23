import torch
from hamcrest import assert_that, equal_to, greater_than

from analog.accuracy import Accuracy
from analog.prototypes import Prototypes


def test_prototypes_recognise_separated_clusters():
    generator = torch.Generator().manual_seed(int(torch.randint(0, 10_000, (1,))))
    centers = torch.randn(5, 24, generator=generator) * 4
    labels = torch.randint(0, 5, (300,), generator=generator)
    features = (centers[labels] + torch.randn(300, 24, generator=generator) * 0.3)[:, :, None, None]
    assert_that(
        Accuracy(Prototypes(3, 10, 7).classifier(features, labels), features, labels).value(),
        greater_than(0.98),
        "Prototypes failed to recognise well separated clusters",
    )


def test_prototypes_count_centroids_and_scaling_as_parameters():
    labels = torch.arange(4).repeat(20)
    assert_that(
        Prototypes(2, 5, 3).classifier(torch.rand(80, 6, 3, 3), labels).size(),
        equal_to(4 * 2 * 6 + 2 * 6),
        "Prototypes miscounted the numbers they store",
    )

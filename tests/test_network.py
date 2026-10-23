import torch
from hamcrest import assert_that, greater_than

from analog.accuracy import Accuracy
from analog.network import Network


def test_network_learns_class_marked_channels():
    labels = torch.randint(0, 3, (96,))
    features = torch.randn(96, 5, 8, 8)
    features[torch.arange(96), labels] += 2.5
    assert_that(
        Accuracy(Network(15, 8, 11, 16).classifier(features, labels), features, labels).value(),
        greater_than(0.9),
        "Network failed to learn channels that mark each class",
    )

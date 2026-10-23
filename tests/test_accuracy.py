import torch
from hamcrest import assert_that, close_to

from analog.accuracy import Accuracy


class FixedClassifier:
    """FixedClassifier answers every query with a predefined label sequence"""

    def __init__(self, answer: torch.Tensor):
        self.answer = answer

    def labels(self, queries: torch.Tensor) -> torch.Tensor:
        return self.answer

    def size(self) -> int:
        return 0


def test_accuracy_counts_share_of_matching_labels():
    assert_that(
        Accuracy(
            FixedClassifier(torch.tensor([3, 1, 4, 1, 5])),
            torch.rand(5, 2, 1, 1),
            torch.tensor([3, 1, 0, 0, 5]),
        ).value(),
        close_to(0.6, 1e-6),
        "Accuracy did not report the share of matching labels",
    )

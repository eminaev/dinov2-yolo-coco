from typing import Protocol

import torch


class Classifier(Protocol):
    """
    Classifier assigns a class label to every encoded image and knows how many
    numbers it stores to do so.
    """

    def labels(self, queries: torch.Tensor) -> torch.Tensor: ...

    def size(self) -> int: ...


class Training(Protocol):
    """
    Training builds a classifier from encoded images and their class labels.
    """

    def classifier(self, features: torch.Tensor, labels: torch.Tensor) -> Classifier: ...

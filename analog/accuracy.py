from typing import final

import torch

from analog.classifier import Classifier


@final
class Accuracy:
    """
    Accuracy is the share of encoded images that a classifier labels correctly.
    """

    def __init__(self, classifier: Classifier, features: torch.Tensor, labels: torch.Tensor):
        self.classifier = classifier
        self.features = features
        self.labels = labels

    def value(self) -> float:
        return float(
            (self.classifier.labels(self.features).cpu() == self.labels.cpu()).float().mean()
        )

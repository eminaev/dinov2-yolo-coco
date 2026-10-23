from typing import Protocol

import torch


class Detector(Protocol):
    """
    Detector finds objects in a batch of letterboxed images and answers, for every
    image, with rows of box corners in square pixels, confidence, and class.
    """

    def detections(self, images: torch.Tensor) -> list[torch.Tensor]: ...

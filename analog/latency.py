import time
from typing import final

import torch

from analog.detector import Detector


@final
class Latency:
    """
    Latency is the median wall time a detector spends on one image passed alone,
    measured after a few warm-up passes and with the GPU synchronised.
    """

    def __init__(self, detector: Detector, images: torch.Tensor, warmup: int):
        self.detector = detector
        self.images = images
        self.warmup = warmup

    def milliseconds(self) -> float:
        for image in self.images[: self.warmup]:
            self.detector.detections(image[None])
        return float(torch.tensor([self.__once(image) for image in self.images]).median())

    def __once(self, image: torch.Tensor) -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        self.detector.detections(image[None])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1000

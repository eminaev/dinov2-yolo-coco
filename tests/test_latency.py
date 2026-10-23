import time

import torch
from hamcrest import assert_that, greater_than_or_equal_to

from analog.latency import Latency


class SlowDetector:
    """SlowDetector spends a known time on every batch and finds nothing"""

    def __init__(self, delay: float):
        self.delay = delay

    def detections(self, images: torch.Tensor) -> list[torch.Tensor]:
        time.sleep(self.delay)
        return [torch.zeros(0, 6) for _ in range(images.shape[0])]


def test_latency_measures_time_per_single_image():
    assert_that(
        Latency(SlowDetector(0.012), torch.zeros(4, 3, 8, 8, dtype=torch.uint8), 1).milliseconds(),
        greater_than_or_equal_to(12.0),
        "Latency reported less time than a single image takes",
    )

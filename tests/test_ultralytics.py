import torch
from hamcrest import assert_that, equal_to

from analog.ultralytics import Ultralytics


class FakeBoxes:
    """FakeBoxes carries detection rows the way Ultralytics results do"""

    def __init__(self, data: torch.Tensor):
        self.data = data


class FakeResult:
    """FakeResult wraps detection rows of one image"""

    def __init__(self, data: torch.Tensor):
        self.boxes = FakeBoxes(data)


class FakeModel:
    """FakeModel answers every prediction with fixed rows and remembers nothing"""

    def __init__(self, rows: torch.Tensor):
        self.rows = rows

    def predict(self, images: torch.Tensor, **options) -> list[FakeResult]:
        return [FakeResult(self.rows * (index + 1)) for index in range(images.shape[0])]


def test_ultralytics_returns_rows_of_every_image():
    rows = torch.rand(3, 6)
    assert_that(
        bool(
            torch.equal(
                Ultralytics(FakeModel(rows), 0.01, 50).detections(
                    torch.zeros(2, 3, 32, 32, dtype=torch.uint8)
                )[1],
                rows * 2,
            )
        ),
        equal_to(True),
        "Ultralytics did not return the detection rows of every image",
    )

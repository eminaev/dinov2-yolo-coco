import math

import torch
from hamcrest import assert_that, equal_to

from analog.coordinator import Coordinator
from analog.prototypes import Centroids


class FlatRepresentation:
    """FlatRepresentation returns one fixed feature grid whatever the images are"""

    def __init__(self, grid: torch.Tensor):
        self.fixed = grid

    def grid(self, images: torch.Tensor) -> torch.Tensor:
        return self.fixed

    def depth(self) -> int:
        return self.fixed.shape[1]

    def size(self) -> int:
        return 0


class SingleSpot(torch.nn.Module):
    """SingleSpot pretends to be detection heads that see one object in one cell"""

    def __init__(self, row: int, column: int):
        super().__init__()
        self.row = row
        self.column = column

    def forward(self, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        heat = torch.full((grid.shape[0], 1, grid.shape[2], grid.shape[3]), -9.0)
        heat[:, 0, self.row, self.column] = 5.0
        pointer = torch.zeros(grid.shape[0], 4, grid.shape[2], grid.shape[3])
        pointer[:, 2:, self.row, self.column] = math.log(2.0)
        return heat, pointer


def test_coordinator_labels_object_by_nearest_prototype():
    grid = torch.zeros(1, 3, 6, 6)
    grid[0, :, 1:4, 1:4] = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1)
    assert_that(
        int(
            Coordinator(
                FlatRepresentation(grid),
                SingleSpot(2, 2),
                Centroids(torch.eye(3), torch.tensor([7, 4, 9]), torch.zeros(3), torch.ones(3)),
                "cpu",
            ).detections(torch.zeros(1, 3, 48, 48, dtype=torch.uint8))[0][0, 5]
        ),
        equal_to(9),
        "Coordinator did not label the object by its nearest prototype",
    )


def test_coordinator_places_box_around_peak():
    assert_that(
        Coordinator(
            FlatRepresentation(torch.rand(1, 3, 6, 6)),
            SingleSpot(1, 4),
            Centroids(torch.eye(3), torch.tensor([0, 1, 2]), torch.zeros(3), torch.ones(3)),
            "cpu",
        )
        .detections(torch.zeros(1, 3, 60, 60, dtype=torch.uint8))[0][0, :4]
        .tolist(),
        equal_to([30.0, 0.0, 50.0, 20.0]),
        "Coordinator did not place the box around the hottest cell",
    )


def test_coordinator_counts_heads_and_prototypes_as_trained():
    assert_that(
        Coordinator(
            FlatRepresentation(torch.rand(1, 3, 6, 6)),
            torch.nn.Linear(4, 5),
            Centroids(torch.eye(3), torch.tensor([0, 1, 2]), torch.zeros(3), torch.ones(3)),
            "cpu",
        ).size(),
        equal_to(4 * 5 + 5 + 9 + 3 + 3),
        "Coordinator miscounted the numbers it learned",
    )

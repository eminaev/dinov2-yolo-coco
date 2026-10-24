import math

import torch
from hamcrest import assert_that, equal_to

from analog.coordinator import Coordinator
from analog.prototypes import Centroids


class FlatPyramid:
    """FlatPyramid returns fixed feature grids whatever the images are"""

    def __init__(self, *grids: torch.Tensor):
        self.fixed = grids

    def grids(self, images: torch.Tensor) -> list[torch.Tensor]:
        return list(self.fixed)

    def depth(self) -> int:
        return self.fixed[0].shape[1]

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


class Silence(torch.nn.Module):
    """Silence pretends to be detection heads that see no object anywhere"""

    def forward(self, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.full((grid.shape[0], 1, grid.shape[2], grid.shape[3]), -9.0),
            torch.zeros(grid.shape[0], 4, grid.shape[2], grid.shape[3]),
        )


def test_coordinator_labels_object_by_nearest_prototype():
    grid = torch.zeros(1, 3, 6, 6)
    grid[0, :, 1:4, 1:4] = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1)
    assert_that(
        int(
            Coordinator(
                FlatPyramid(grid),
                torch.nn.ModuleList([SingleSpot(2, 2)]),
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
            FlatPyramid(torch.rand(1, 3, 6, 6)),
            torch.nn.ModuleList([SingleSpot(1, 4)]),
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
            FlatPyramid(torch.rand(1, 3, 6, 6)),
            torch.nn.ModuleList([torch.nn.Linear(4, 5)]),
            Centroids(torch.eye(3), torch.tensor([0, 1, 2]), torch.zeros(3), torch.ones(3)),
            "cpu",
        ).size(),
        equal_to(4 * 5 + 5 + 9 + 3 + 3),
        "Coordinator miscounted the numbers it learned",
    )


def test_coordinator_decodes_coarse_level_with_its_own_stride():
    assert_that(
        [0.0, 0.0, 32.0, 32.0]
        in Coordinator(
            FlatPyramid(torch.rand(1, 3, 6, 6), torch.rand(1, 3, 3, 3)),
            torch.nn.ModuleList([SingleSpot(1, 1), SingleSpot(1, 1)]),
            Centroids(torch.eye(3), torch.tensor([0, 1, 2]), torch.zeros(3), torch.ones(3)),
            "cpu",
        )
        .detections(torch.zeros(1, 3, 48, 48, dtype=torch.uint8))[0][:, :4]
        .tolist(),
        equal_to(True),
        "Coordinator did not decode the coarse level with its own stride",
    )


def test_coordinator_writes_itself_into_file(tmp_path):
    Coordinator(
        FlatPyramid(torch.rand(1, 3, 6, 6)),
        torch.nn.ModuleList([torch.nn.Linear(3, 2)]),
        Centroids(torch.eye(3), torch.tensor([0, 1, 2]), torch.zeros(3), torch.ones(3)),
        "cpu",
    ).save(tmp_path / "ведро" / "coordinator.pt")
    assert_that(
        (tmp_path / "ведро" / "coordinator.pt").stat().st_size > 0,
        equal_to(True),
        "Coordinator did not write itself into the file",
    )


def test_coordinator_decodes_each_level_with_its_own_heads():
    assert_that(
        Coordinator(
            FlatPyramid(torch.rand(1, 3, 6, 6), torch.rand(1, 3, 3, 3)),
            torch.nn.ModuleList([Silence(), SingleSpot(1, 1)]),
            Centroids(torch.eye(3), torch.tensor([0, 1, 2]), torch.zeros(3), torch.ones(3)),
            "cpu",
        )
        .detections(torch.zeros(1, 3, 48, 48, dtype=torch.uint8))[0][0, :4]
        .tolist(),
        equal_to([0.0, 0.0, 32.0, 32.0]),
        "Coordinator did not decode the coarse level with its own heads",
    )


def test_coordinator_counts_shared_heads_once():
    shared = torch.nn.Linear(6, 7)
    assert_that(
        Coordinator(
            FlatPyramid(torch.rand(1, 3, 6, 6), torch.rand(1, 3, 3, 3)),
            torch.nn.ModuleList([shared, shared]),
            Centroids(torch.eye(3), torch.tensor([0, 1, 2]), torch.zeros(3), torch.ones(3)),
            "cpu",
        ).size(),
        equal_to(6 * 7 + 7 + 9 + 3 + 3),
        "Coordinator counted shared heads more than once",
    )

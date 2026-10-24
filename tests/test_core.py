import torch
from hamcrest import assert_that, equal_to

from analog.core import Core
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


class FixedGate(torch.nn.Module):
    """FixedGate pretends to be a gated stage that always finds the same boxes"""

    def __init__(self, boxes: torch.Tensor, scores: torch.Tensor):
        super().__init__()
        self.boxes = boxes
        self.scores = scores
        self.weight = torch.nn.Parameter(torch.zeros(5))

    def found(
        self, grid: torch.Tensor, stride: float, count: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.boxes[None].expand(grid.shape[0], -1, -1), self.scores[None].expand(
            grid.shape[0], -1
        )


def test_core_names_object_by_nearest_prototypes():
    grid = torch.zeros(1, 3, 6, 6)
    grid[0, :, 1:4, 1:4] = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1)
    assert_that(
        int(
            Core(
                FlatPyramid(grid),
                torch.nn.ModuleList(
                    [FixedGate(torch.tensor([[8.0, 8.0, 32.0, 32.0]]), torch.tensor([0.9]))]
                ),
                [Centroids(torch.eye(3), torch.tensor([6, 2, 8]), torch.zeros(3), torch.ones(3))]
                * 3,
                "cpu",
            ).detections(torch.zeros(1, 3, 48, 48, dtype=torch.uint8))[0][0, 5]
        ),
        equal_to(8),
        "Core did not name the object by its nearest prototypes",
    )


def test_core_suppresses_duplicate_boxes():
    assert_that(
        Core(
            FlatPyramid(torch.rand(1, 3, 6, 6)),
            torch.nn.ModuleList(
                [
                    FixedGate(
                        torch.tensor([[8.0, 8.0, 32.0, 32.0], [9.0, 8.0, 32.0, 33.0]]),
                        torch.tensor([0.9, 0.7]),
                    )
                ]
            ),
            [Centroids(torch.eye(3), torch.tensor([0, 1, 2]), torch.zeros(3), torch.ones(3))] * 3,
            "cpu",
        )
        .detections(torch.zeros(1, 3, 48, 48, dtype=torch.uint8))[0]
        .shape[0],
        equal_to(3),
        "Core kept a duplicate of the same object",
    )


def test_core_counts_submodels_and_prototypes_as_trained():
    assert_that(
        Core(
            FlatPyramid(torch.rand(1, 3, 6, 6)),
            torch.nn.ModuleList(
                [FixedGate(torch.tensor([[8.0, 8.0, 32.0, 32.0]]), torch.tensor([0.9]))]
            ),
            [Centroids(torch.eye(3), torch.tensor([0, 1, 2]), torch.zeros(3), torch.ones(3))] * 3,
            "cpu",
        ).size(),
        equal_to(5 + 3 * (9 + 3 + 3)),
        "Core miscounted the numbers it learned",
    )


def test_core_classifies_perfect_boxes():
    grid = torch.zeros(1, 3, 6, 6)
    grid[0, :, 3:6, 0:2] = torch.tensor([0.0, 1.0, 0.0]).view(3, 1, 1)
    assert_that(
        Core(
            FlatPyramid(grid),
            torch.nn.ModuleList(
                [FixedGate(torch.tensor([[8.0, 8.0, 32.0, 32.0]]), torch.tensor([0.9]))]
            ),
            [Centroids(torch.eye(3), torch.tensor([4, 7, 1]), torch.zeros(3), torch.ones(3))] * 3,
            "cpu",
        )
        .classified(
            torch.zeros(1, 3, 48, 48, dtype=torch.uint8),
            [torch.tensor([[5.0, 0.0, 24.0, 16.0, 48.0]])],
        )[1]
        .tolist(),
        equal_to([7]),
        "Core did not classify the perfect box by its nearest prototypes",
    )

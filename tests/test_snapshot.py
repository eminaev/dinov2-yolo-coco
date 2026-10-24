import torch
from hamcrest import assert_that, equal_to

from analog.coordinator import Coordinator
from analog.heads import Heads
from analog.prototypes import Centroids
from analog.relations import Relations
from analog.snapshot import Snapshot
from analog.strata import Strata


def test_snapshot_restores_coordinator_that_detects_identically(tmp_path):
    torch.manual_seed(7)
    pyramid = Strata(Relations(4, (1.0, 2.0), 3), (1, 2))
    images = torch.randint(0, 256, (2, 3, 40, 40), dtype=torch.uint8)
    coordinator = Coordinator(
        pyramid,
        torch.nn.ModuleList([Heads(pyramid.depth(), 6), Heads(pyramid.depth(), 5)]).eval(),
        Centroids(
            torch.nn.functional.normalize(torch.randn(5, pyramid.depth()), dim=1),
            torch.tensor([3, 0, 3, 1, 2]),
            torch.randn(pyramid.depth()),
            torch.rand(pyramid.depth()) + 0.5,
        ),
        "cpu",
    )
    coordinator.save(tmp_path / "snapshot.pt")
    assert_that(
        torch.equal(
            torch.cat(
                Snapshot(tmp_path / "snapshot.pt", "cpu").coordinator(pyramid).detections(images)
            ),
            torch.cat(coordinator.detections(images)),
        ),
        equal_to(True),
        "Snapshot did not restore a coordinator that detects identically",
    )

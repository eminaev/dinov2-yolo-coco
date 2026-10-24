import copy

import torch
from hamcrest import assert_that, equal_to, greater_than

from analog.detection import Detection
from analog.evaluation import Evaluation
from analog.heads import Heads
from analog.prototypes import Prototypes
from analog.relations import Relations
from analog.scenes import Scenes
from analog.strata import Strata
from tests.squares import squares


def test_detection_learns_to_find_coloured_squares(tmp_path):
    squares(tmp_path, 32, int(torch.randint(0, 1000, (1,))))
    torch.manual_seed(3)
    assert_that(
        Evaluation(
            Detection(
                60,
                torch.nn.ModuleList([Heads(Relations(4, (1.0, 2.0), 4).depth(), 16)] * 2),
                Prototypes(1, 5, 2),
                "cpu",
            ).detector(Strata(Relations(4, (1.0, 2.0), 4), (1, 2)), Scenes(tmp_path, "val", 64), 8),
            Scenes(tmp_path, "val", 64),
            tmp_path / "val.json",
            8,
        ).precision()[1],
        greater_than(0.5),
        "Detection failed to learn where coloured squares are",
    )


def test_detection_trains_heads_of_each_level_apart(tmp_path):
    squares(tmp_path, 8, int(torch.randint(0, 1000, (1,))))
    torch.manual_seed(5)
    first = Heads(Relations(4, (1.0, 2.0), 3).depth(), 4)
    heads = torch.nn.ModuleList([first, copy.deepcopy(first)])
    Detection(3, heads, Prototypes(1, 3, 4), "cpu").detector(
        Strata(Relations(4, (1.0, 2.0), 3), (1, 2)), Scenes(tmp_path, "val", 64), 4
    )
    assert_that(
        torch.equal(
            heads[0].state_dict()["pointer.0.weight"], heads[1].state_dict()["pointer.0.weight"]
        ),
        equal_to(False),
        "Detection did not train the heads of each level apart",
    )

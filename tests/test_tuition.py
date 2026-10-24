import torch
from hamcrest import assert_that, greater_than

from analog.evaluation import Evaluation
from analog.prototypes import Prototypes
from analog.relations import Relations
from analog.scenes import Scenes
from analog.stage import Stage
from analog.strata import Strata
from analog.tuition import Tuition
from tests.squares import squares


def test_tuition_learns_to_find_coloured_squares(tmp_path):
    squares(tmp_path, 32, int(torch.randint(0, 1000, (1,))))
    torch.manual_seed(4)
    depth = Relations(4, (1.0, 2.0), 4).depth()
    assert_that(
        Evaluation(
            Tuition(
                60,
                torch.nn.ModuleList([Stage(depth, 16, 2), Stage(depth, 16, 2)]),
                Prototypes(2, 5, 3),
                "cpu",
            ).detector(Strata(Relations(4, (1.0, 2.0), 4), (1, 2)), Scenes(tmp_path, "val", 64), 8),
            Scenes(tmp_path, "val", 64),
            tmp_path / "val.json",
            8,
        ).precision()[1],
        greater_than(0.5),
        "Tuition failed to teach the cascade where coloured squares are",
    )

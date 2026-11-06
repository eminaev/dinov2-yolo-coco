import torch
from hamcrest import assert_that, greater_than
from ultralytics.nn.modules.head import Detect

from analog.drill import Drill
from analog.evaluation import Evaluation
from analog.ladder import Ladder
from analog.relations import Relations
from analog.scenes import Scenes
from tests.squares import squares


def test_drill_learns_to_find_coloured_squares(tmp_path):
    torch.manual_seed(11)
    squares(tmp_path, 32, int(torch.randint(0, 1000, (1,))))
    detect = Detect(2, 16, False, (16, 16, 16))
    detect.stride = torch.tensor([2.0, 4.0, 8.0])
    detect.bias_init()
    assert_that(
        Evaluation(
            Drill(40, Ladder(Relations(4, (1.0, 2.0), 4).depth(), 16), detect, "cpu").detector(
                Relations(4, (1.0, 2.0), 4), Scenes(tmp_path, "val", 64), 8
            ),
            Scenes(tmp_path, "val", 64),
            tmp_path / "val.json",
            8,
        ).precision()[1],
        greater_than(0.5),
        "Drill failed to teach the head where coloured squares are",
    )

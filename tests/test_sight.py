import torch
from hamcrest import assert_that, equal_to
from ultralytics.nn.modules.head import Detect

from analog.ladder import Ladder
from analog.relations import Relations
from analog.sight import Sight


def test_sight_answers_every_image_with_six_columns():
    detect = Detect(3, 16, False, (8, 8, 8))
    detect.stride = torch.tensor([2.0, 4.0, 8.0])
    assert_that(
        [
            rows.shape[1]
            for rows in Sight(
                Relations(4, (1.0,), 3), Ladder(Relations(4, (1.0,), 3).depth(), 8), detect, "cpu"
            ).detections(torch.randint(0, 255, (2, 3, 48, 48), dtype=torch.uint8))
        ],
        equal_to([6, 6]),
        "Sight did not answer every image with rows of six columns",
    )


def test_sight_counts_parameters_of_ladder_and_head():
    ladder = Ladder(11, 6)
    detect = Detect(2, 16, False, (6, 6, 6))
    assert_that(
        Sight(Relations(4, (1.0,), 3), ladder, detect, "cpu").size(),
        equal_to(
            sum(parameter.numel() for parameter in ladder.parameters())
            + sum(parameter.numel() for parameter in detect.parameters())
        ),
        "Sight miscounted the parameters of its ladder and head",
    )

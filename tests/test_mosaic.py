import torch
from hamcrest import assert_that, equal_to, greater_than

from analog.mosaic import Mosaic
from analog.scenes import Scenes
from analog.varied import Varied
from tests.squares import squares


def test_mosaic_keeps_side_of_square(tmp_path):
    squares(tmp_path, 10, 23)
    torch.manual_seed(1)
    mosaic = Mosaic(Varied(Scenes(tmp_path, "val", 64), 0.5, 1.5), 1.0)
    assert_that(
        {tuple(mosaic[index][0].shape) for index in range(len(mosaic))},
        equal_to({(3, 64, 64)}),
        "Mosaic did not keep the side of the square",
    )


def test_mosaic_boxes_follow_coloured_squares(tmp_path):
    squares(tmp_path, 40, 58)
    torch.manual_seed(3)
    mosaic = Mosaic(Varied(Scenes(tmp_path, "val", 64), 0.6, 1.4), 1.0)
    items = [mosaic[index] for index in range(len(mosaic))]
    assert_that(
        all(
            image[:, int((box[2] + box[4]) / 2), int((box[1] + box[3]) / 2)].max() > 150
            for image, boxes, _, _ in items
            for box in boxes
        ),
        equal_to(True),
        "Mosaic moved boxes away from the coloured squares",
    )


def test_mosaic_mixes_classes_of_several_pictures(tmp_path):
    squares(tmp_path, 40, 91)
    torch.manual_seed(7)
    mosaic = Mosaic(Varied(Scenes(tmp_path, "val", 64), 1.0, 1.0), 1.0)
    assert_that(
        sum(len(set(mosaic[index][1][:, 0].tolist())) == 2 for index in range(len(mosaic)))
        / len(mosaic),
        greater_than(0.1),
        "Mosaic did not mix squares of several pictures into one",
    )

import torch
from hamcrest import all_of, assert_that, equal_to, greater_than, less_than

from analog.scenes import Scenes
from analog.varied import Varied
from tests.squares import squares


def test_varied_scenes_keep_side_of_square(tmp_path):
    squares(tmp_path, 12, 41)
    torch.manual_seed(2)
    varied = Varied(Scenes(tmp_path, "val", 64), 0.5, 1.5)
    assert_that(
        {tuple(varied[index][0].shape) for index in range(len(varied))},
        equal_to({(3, 64, 64)}),
        "Varied scenes did not keep the side of the square",
    )


def test_varied_boxes_follow_coloured_squares(tmp_path):
    squares(tmp_path, 40, 77)
    torch.manual_seed(9)
    varied = Varied(Scenes(tmp_path, "val", 64), 0.55, 1.45)
    items = [varied[index] for index in range(len(varied))]
    assert_that(
        all(
            image[:, int((box[2] + box[4]) / 2), int((box[1] + box[3]) / 2)].max() > 150
            for image, boxes, _, _ in items
            for box in boxes
        ),
        equal_to(True),
        "Varied scenes moved boxes away from the coloured squares",
    )


def test_varied_scenes_mirror_about_half_of_pictures(tmp_path):
    squares(tmp_path, 40, 13)
    torch.manual_seed(4)
    scenes = Scenes(tmp_path, "val", 64)
    varied = Varied(scenes, 1.0, 1.0)
    assert_that(
        sum(not torch.equal(varied[index][0], scenes[index][0]) for index in range(len(scenes)))
        / len(scenes),
        all_of(greater_than(0.2), less_than(0.8)),
        "Varied scenes did not mirror about half of the pictures",
    )

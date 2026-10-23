import numpy
import torch
from hamcrest import assert_that, equal_to
from PIL import Image

from analog.scenes import Scenes


def test_scenes_place_boxes_into_letterboxed_pixels(tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    Image.fromarray(numpy.zeros((100, 200, 3), dtype=numpy.uint8)).save(
        tmp_path / "images" / "val" / "000000000042.jpg"
    )
    (tmp_path / "labels" / "val" / "000000000042.txt").write_text("3 0.5 0.5 0.2 0.4")
    assert_that(
        Scenes(tmp_path, "val", 100)[0][1].round(decimals=3).tolist(),
        equal_to([[3.0, 40.0, 15.0, 60.0, 35.0]]),
        "Scenes misplaced a box inside the letterboxed image",
    )


def test_scenes_read_image_identifier_from_file_name(tmp_path):
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "labels" / "train").mkdir(parents=True)
    Image.fromarray(numpy.zeros((30, 30, 3), dtype=numpy.uint8)).save(
        tmp_path / "images" / "train" / "000000000777.jpg"
    )
    (tmp_path / "labels" / "train" / "000000000777.txt").write_text("")
    assert_that(
        Scenes(tmp_path, "train", 32)[0][3],
        equal_to(777),
        "Scenes did not read the image identifier from the file name",
    )


def test_scenes_collate_boxes_into_list(tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    for index, text in ((1, "0 0.5 0.5 0.1 0.1"), (2, "1 0.3 0.3 0.2 0.2\n2 0.6 0.6 0.2 0.2")):
        Image.fromarray(numpy.zeros((40, 40, 3), dtype=numpy.uint8)).save(
            tmp_path / "images" / "val" / f"{index:012d}.jpg"
        )
        (tmp_path / "labels" / "val" / f"{index:012d}.txt").write_text(text)
    scenes = Scenes(tmp_path, "val", 40)
    assert_that(
        [len(boxes) for boxes in scenes.collated([scenes[0], scenes[1]])[1]],
        equal_to([1, 2]),
        "Scenes did not keep boxes of every image apart when collating",
    )


def test_scenes_tolerate_missing_label_file(tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True)
    Image.fromarray(numpy.zeros((30, 30, 3), dtype=numpy.uint8)).save(
        tmp_path / "images" / "val" / "000000000005.jpg"
    )
    assert_that(
        tuple(Scenes(tmp_path, "val", 32)[0][1].shape),
        equal_to((0, 5)),
        "Scenes did not treat a missing label file as an empty scene",
    )


def test_scenes_keep_scale_per_image(tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True)
    Image.fromarray(numpy.zeros((50, 25, 3), dtype=numpy.uint8)).save(
        tmp_path / "images" / "val" / "000000000009.jpg"
    )
    assert_that(
        float(torch.tensor(Scenes(tmp_path, "val", 200)[0][2])),
        equal_to(4.0),
        "Scenes lost the scale between original and letterboxed pixels",
    )

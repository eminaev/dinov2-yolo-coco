import torch
from hamcrest import assert_that, close_to, equal_to

from analog.relations import Relations


def test_relations_ignore_global_brightness_shift():
    image = torch.rand(2, 3, 64, 64) * 0.5 + 0.2
    relations = Relations(8, (1.0, 2.0), 4)
    assert_that(
        float((relations.grid(image + 0.17) - relations.grid(image)).abs().max()),
        close_to(0.0, 1e-4),
        "Relations changed after a global brightness shift",
    )


def test_relations_shrink_image_into_cells():
    relations = Relations(8, (1.0, 3.0), 6)
    assert_that(
        tuple(relations.grid(torch.rand(3, 3, 96, 72)).shape[2:]),
        equal_to((12, 9)),
        "Relations did not shrink the image into eight pixel cells",
    )


def test_relations_report_their_depth():
    relations = Relations(4, (1.0, 2.0, 4.0), 5)
    assert_that(
        relations.grid(torch.rand(1, 3, 32, 32)).shape[1],
        equal_to(relations.depth()),
        "Relations reported a depth that differs from the grid they produce",
    )


def test_relations_have_no_parameters():
    assert_that(
        Relations(8, (2.0,), 3).size(),
        equal_to(0),
        "Relations claimed trainable parameters although they are fixed",
    )

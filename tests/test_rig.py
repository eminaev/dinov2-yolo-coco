import torch
from hamcrest import assert_that, equal_to

from analog.rig import Rig


def test_rig_shows_head_as_last_layer_of_model():
    head = torch.nn.Conv2d(3, 5, 1)
    assert_that(Rig(head).model[-1] is head, equal_to(True), "Rig hid the head it presents")

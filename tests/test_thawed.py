import timm
import torch
from hamcrest import assert_that, close_to

from analog.foundation import Foundation
from analog.ladder import Ladder
from analog.thawed import Thawed
from analog.trunk import Trunk


def test_thawed_trunk_reproduces_whole_frozen_foundation():
    torch.manual_seed(3)
    backbone = timm.models.VisionTransformer(
        img_size=16, patch_size=4, embed_dim=8, depth=4, num_heads=2, dynamic_img_size=True
    ).eval()
    ladder = Ladder(8, 5).eval()
    pictures = torch.rand(2, 3, 24, 16)
    assert_that(
        max(
            float((thawed - frozen).abs().max())
            for thawed, frozen in zip(
                Thawed(backbone.blocks[3:], backbone.norm, ladder, 4)(
                    Trunk(backbone, 3).grid(pictures), pictures
                ),
                ladder(Foundation(backbone, 8, 4).grid(pictures), pictures),
                strict=True,
            )
        ),
        close_to(0.0, 1e-5),
        "Thawed blocks on a trunk did not reproduce the whole foundation",
    )


def test_thawed_blocks_learn_at_tenth_of_rate():
    backbone = timm.models.VisionTransformer(
        img_size=16, patch_size=4, embed_dim=6, depth=2, num_heads=2, dynamic_img_size=True
    )
    assert_that(
        Thawed(backbone.blocks[1:], backbone.norm, Ladder(6, 3), 4).groups(0.37)[0]["lr"],
        close_to(0.037, 1e-9),
        "Thawed blocks did not learn at a tenth of the ladder rate",
    )

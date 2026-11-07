import timm
import torch
from hamcrest import assert_that, equal_to

from analog.trunk import Trunk


def test_trunk_hands_over_class_token_with_patch_tokens():
    assert_that(
        Trunk(
            timm.models.VisionTransformer(
                img_size=16, patch_size=4, embed_dim=8, depth=3, num_heads=2, dynamic_img_size=True
            ),
            2,
        )
        .grid(torch.rand(2, 3, 12, 20))
        .shape[1],
        equal_to(16),
        "Trunk lost the class token or some patch tokens",
    )


def test_trunk_counts_only_its_frozen_part():
    backbone = timm.models.VisionTransformer(
        img_size=16, patch_size=4, embed_dim=8, depth=3, num_heads=2, dynamic_img_size=True
    )
    assert_that(
        Trunk(backbone, 1).size(),
        equal_to(
            sum(parameter.numel() for parameter in backbone.parameters())
            - sum(parameter.numel() for parameter in backbone.blocks[1:].parameters())
            - sum(parameter.numel() for parameter in backbone.norm.parameters())
        ),
        "Trunk counted parameters it does not freeze",
    )

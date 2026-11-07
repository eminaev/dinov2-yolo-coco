import torch
from hamcrest import assert_that, close_to, greater_than

from analog.ladder import Ladder
from analog.rooted import Rooted
from analog.stem import Stem


def test_rooted_ladder_starts_as_ladder_alone():
    torch.manual_seed(6)
    ladder = Ladder(9, 7).eval()
    grid = torch.rand(2, 9, 8, 8)
    pictures = torch.rand(2, 3, 112, 112)
    assert_that(
        max(
            float((rooted - alone).abs().max())
            for rooted, alone in zip(
                Rooted(ladder, Stem(12), 12, 7).eval()(grid, pictures),
                ladder(grid, pictures),
                strict=True,
            )
        ),
        close_to(0.0, 1e-6),
        "Rooted ladder did not start as the ladder alone",
    )


def test_rooted_ladder_lets_pixels_reach_finest_step():
    torch.manual_seed(8)
    rooted = Rooted(Ladder(5, 6), Stem(10), 10, 6).eval()
    for projection in rooted.projections:
        torch.nn.init.normal_(projection.weight)
    grid = torch.rand(1, 5, 6, 6)
    assert_that(
        float(
            (rooted(grid, torch.rand(1, 3, 84, 84))[0] - rooted(grid, torch.rand(1, 3, 84, 84))[0])
            .abs()
            .max()
        ),
        greater_than(1e-3),
        "Rooted ladder ignored the pixels on its finest step",
    )


def test_rooted_ladder_learns_with_stem_at_given_rate():
    rooted = Rooted(Ladder(4, 3), Stem(5), 5, 3)
    assert_that(
        len(rooted.groups(0.002)[0]["params"]),
        greater_than(len(list(rooted.ladder.parameters()))),
        "Rooted ladder left its stem out of learning",
    )

from typing import final

import torch
import torch.nn.functional as fn

from analog.pooled import Pooled


@final
class Prototypes:
    """
    Prototypes is gradient-free training that summarises every class by several
    spherical k-means centroids in a standardised pooled feature space, following
    the proto-cluster submodel that TAPe+ML uses instead of a trained head.
    """

    def __init__(self, count: int, rounds: int, seed: int):
        self.count = count
        self.rounds = rounds
        self.seed = seed

    def classifier(self, features: torch.Tensor, labels: torch.Tensor) -> "Centroids":
        vectors = Pooled(features).tensor()
        center = vectors.mean(0)
        scale = vectors.std(0) + 1e-6
        points = fn.normalize((vectors - center) / scale, dim=1)
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        classes = labels.unique()
        return Centroids(
            torch.cat([self.__centroids(points[labels == kind], generator) for kind in classes]),
            classes.to(points.device).repeat_interleave(self.count),
            center,
            scale,
        )

    def __centroids(self, points: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        centroids = points[
            torch.randint(0, points.shape[0], (self.count,), generator=generator).to(points.device)
            if points.shape[0] < self.count
            else torch.randperm(points.shape[0], generator=generator)[: self.count].to(
                points.device
            )
        ]
        for _ in range(self.rounds):
            members = fn.one_hot((points @ centroids.T).argmax(1), self.count).float()
            sums = members.T @ points
            centroids = torch.where(
                members.sum(0, keepdim=True).T > 0, fn.normalize(sums, dim=1), centroids
            )
        return centroids


@final
class Centroids:
    """
    Centroids is a classifier that labels an image by the class owning the most
    similar prototype.
    """

    def __init__(
        self,
        centroids: torch.Tensor,
        owners: torch.Tensor,
        center: torch.Tensor,
        scale: torch.Tensor,
    ):
        self.centroids = centroids
        self.owners = owners
        self.center = center
        self.scale = scale

    def labels(self, queries: torch.Tensor) -> torch.Tensor:
        return self.scores(queries).argmax(1)

    def scores(self, queries: torch.Tensor) -> torch.Tensor:
        similarities = (
            fn.normalize((Pooled(queries).tensor() - self.center) / self.scale, dim=1)
            @ self.centroids.T
        ).float()
        return torch.full(
            (similarities.shape[0], int(self.owners.max()) + 1), -2.0, device=similarities.device
        ).scatter_reduce(1, self.owners.expand(similarities.shape[0], -1), similarities, "amax")

    def size(self) -> int:
        return self.centroids.numel() + self.center.numel() + self.scale.numel()

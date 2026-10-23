from typing import final

import torch
import torch.nn.functional as fn


@final
class Network:
    """
    Network is gradient training of the same small three-layer convolutional
    classifier on any representation, which reproduces the controlled Imagenette
    experiment where TAPe+ML compares its data against raw pixels.
    """

    def __init__(self, epochs: int, width: int, seed: int, batch: int):
        self.epochs = epochs
        self.width = width
        self.seed = seed
        self.batch = batch

    def classifier(self, features: torch.Tensor, labels: torch.Tensor) -> "Trained":
        torch.manual_seed(self.seed)
        module = torch.nn.Sequential(
            *[
                layer
                for inner, outer in (
                    (features.shape[1], self.width),
                    (self.width, self.width * 2),
                    (self.width * 2, self.width * 4),
                )
                for layer in (
                    torch.nn.Conv2d(inner, outer, 3, padding=1, bias=False),
                    torch.nn.BatchNorm2d(outer),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2, ceil_mode=True),
                )
            ],
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(self.width * 4, int(labels.max()) + 1),
        ).to(features.device)
        optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3, weight_decay=0.05)
        targets = labels.to(features.device)
        for _ in range(self.epochs):
            for indices in torch.randperm(features.shape[0], device=features.device).split(
                self.batch
            ):
                optimizer.zero_grad()
                fn.cross_entropy(module(features[indices].float()), targets[indices]).backward()
                optimizer.step()
        return Trained(module.eval(), self.batch)


@final
class Trained:
    """
    Trained is a convolutional classifier whose weights were fitted by gradient descent.
    """

    def __init__(self, module: torch.nn.Module, batch: int):
        self.module = module
        self.batch = batch

    def labels(self, queries: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.cat(
                [self.module(chunk.float()).argmax(1) for chunk in queries.split(self.batch)]
            )

    def size(self) -> int:
        return sum(parameter.numel() for parameter in self.module.parameters())

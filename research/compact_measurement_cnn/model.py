"""Small deployable heads for 64x48 depth or relative translation."""
import torch
from torch import nn
from torch.nn import functional as F


class MeasurementCNN(nn.Module):
    def __init__(self, task):
        super().__init__()
        if task not in ("depth", "translation"):
            raise ValueError(f"unknown task {task}")
        self.task = task
        self.first = nn.Conv2d(3 if task == "depth" else 5, 8, 3, 2, 1)
        self.second = nn.Conv2d(8, 12, 3, 2, 1)
        self.third = nn.Conv2d(12, 16, 3, 2, 1)
        if task == "depth":
            self.output = nn.Conv2d(28, 1, 1)
        else:
            self.hidden = nn.Linear(16 * 6 * 8 + 19, 16)
            self.output = nn.Linear(16, 3)

    def forward(self, image, aux=None):
        first = F.relu(self.first(image))
        second = F.relu(self.second(first))
        third = F.relu(self.third(second))
        if self.task == "depth":
            context = F.interpolate(third, scale_factor=2, mode="nearest")
            return self.output(torch.cat((second, context), dim=1))[:, 0]
        features = torch.cat((third.flatten(1), aux), dim=1)
        return self.output(F.relu(self.hidden(features)))

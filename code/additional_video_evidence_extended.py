"""Optional spatial and temporal residuals for the video classifier."""

import os
import os
import torch
from torch import nn


class SpatialEvidence(nn.Module):
    """Score local patches before global pooling removes their location."""

    def __init__(self, channels, classes=20, width=32):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, width, 1, bias=False),
            nn.GroupNorm(4, width),
            nn.GELU(),
        )
        self.attend = nn.Conv2d(width, 1, 1)
        self.classify = nn.Linear(width, classes, bias=False)
        nn.init.zeros_(self.classify.weight)

    def forward(self, feature_map):
        patches = self.encode(feature_map).flatten(2)
        weights = self.attend(patches.unsqueeze(-1)).flatten(2).softmax(-1)
        selective = (patches * weights).sum(-1)
        return self.classify(selective - patches.mean(-1))


class TemporalEvidence(nn.Module):
    """Learn an ordered residual from differences between valid neighbours."""

    def __init__(self, channels, classes=20, width=32):
        super().__init__()
        kernel=int(os.environ.get("AFC_KERNEL","3"))
        if kernel not in (1,3,5,7):raise ValueError("Unsupported AFC kernel")
        self.project = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, width))
        self.mix = nn.Sequential(
            nn.Conv1d(width, width, kernel, padding=kernel//2, groups=width, bias=False),
            nn.GELU(),
            nn.Conv1d(width, classes, 1, bias=False),
        )
        nn.init.zeros_(self.mix[-1].weight)

    def forward(self, descriptors, mask):
        embeddings = self.project(descriptors)
        valid_pairs = mask[:, 1:] & mask[:, :-1]
        changes = (embeddings[:, 1:] - embeddings[:, :-1]) * valid_pairs[..., None]
        changes = torch.cat((torch.zeros_like(embeddings[:, :1]), changes), dim=1)
        logits = self.mix(changes.transpose(1, 2)).transpose(1, 2)
        return logits * mask[..., None]

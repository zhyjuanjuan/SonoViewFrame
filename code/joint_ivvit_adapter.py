"""Load the IV-ViT authors' published ViT-B/16 route with 20-class output heads."""
import configparser
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


def create_ivvit(repository):
    sys.path.insert(0, str(repository))
    from models.pretrain import model_urls
    from models.vit_video import IVViT

    config = configparser.ConfigParser()
    config.read(repository / "config.ini")
    for mode in ("image", "video"):
        config[mode] = {"num_class": "20"}
    # The published loader declares the ImageNet-1K URL but leaves its ViT
    # branch undefined. Load the declared state explicitly, checking each
    # non-classifier tensor. The target labels require two new linear heads.
    source = torch.hub.load_state_dict_from_url(model_urls["vit_b_16"], check_hash=True, progress=False)
    args = SimpleNamespace(model="ViT", pretrain="None", dataset_names=["image", "video"])

    class TargetIVViT(IVViT):
        def input_is_video(self, x):
            # The upstream implementation tests len(x), which is the batch size.
            return x.ndim == 5

    model = TargetIVViT(args, config)
    state = {}
    for name, value in source.items():
        if name.startswith("heads."):
            continue
        name = name.replace(".mlp.0.", ".mlp.linear_1.").replace(".mlp.3.", ".mlp.linear_2.")
        state[name] = value
    missing, extra = model.base_model.load_state_dict(state, strict=False)
    assert not extra and all(name.startswith("heads.") for name in missing), (missing, extra)
    assert len(state) >= 100

    class Inputs(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, x, mode):
            if mode == "video":
                x = x.permute(0, 2, 1, 3, 4).contiguous()
            else:
                x = x[:, :, 0].contiguous()
            return self.model(x, mode)

    return Inputs(), int(config["ViT"]["num_frames"])

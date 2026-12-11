"""Downstream adaptation of authors' native image/video networks to unpaired Hospital cohorts.

Use the original published backbone and input routes with target label heads. The
downstream optimizer and validation selection below are specific to this dataset.
"""
import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from run_unfrozen_video_ladder import Cases, pack, read, splits


def write_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def build(method, vendors):
    sys.path.insert(0, str(vendors / "omnivore"))
    if method == "omnivore":
        from omnivore.models.omnivore_model import omnivore_swinT
        net = omnivore_swinT(pretrained=True, progress=False)
        net.heads["image"] = nn.Linear(net.heads["image"].in_features, 20)
        net.heads["video"][-1] = nn.Linear(net.heads["video"][-1].in_features, 20)
        return net, 16
    if method == "omnimae":
        from omnimae.omni_mae_model import vit_base_mae_finetune_ssv2
        net = vit_base_mae_finetune_ssv2(pretrained=True)
        net.head = nn.Linear(net.head.in_features, 20)
        return net, 16
    from joint_ivvit_adapter import create_ivvit
    return create_ivvit(vendors / "IV-ViT")


def collect_handheld(data):
    grouped = defaultdict(list)
    for r in read(data / "manifests/palm/test_corrected/frames.csv"):
        grouped[r["video_sha256"]].append(r)
    items = []
    for video in sorted(grouped):
        frames = sorted(grouped[video], key=lambda row: int(row["frame_index"]))
        labels = {int(r["class_id"]) for r in frames}
        assert len(labels) == 1
        items.append(([r["image_relative_path"] for r in frames], labels.pop(), [[-1, -1]] * len(frames)))
    return items


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--method", choices=["omnimae", "omnivore", "ivvit"], required=True)
    parser.add_argument("--vendors", type=Path, default=Path(os.environ.get("MIDL_VENDOR_ROOT", "vendors")))
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("MIDL_DATA_ROOT", "data/native_video_datasets")))
    parser.add_argument("--manifest", type=Path, default=Path(os.environ.get("MIDL_MANIFEST_ROOT", "manifests")))
    parser.add_argument("--domain", choices=["hospital", "ev9v"], default="hospital")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--video-batch", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    net, frames = build(args.method, args.vendors)
    net.cuda()
    folder = args.vendors / "joint_paper_runs" / args.method / str(args.seed)
    folder.mkdir(exist_ok=True, parents=True)
    output = folder / args.domain
    output.mkdir(exist_ok=True)
    if args.domain == "ev9v":
        base = args.vendors / "ev9v_five_view"
        net.load_state_dict(torch.load(folder / "hospital" / "locked.pt", weights_only=True))
        unmapped = [i for i in range(20) if i not in range(2,7)]
        video = defaultdict(list)
        ids = set()
        for row in read(base / "cases.csv"):
            assert row["case"] not in ids
            ids.add(row["case"])
            part = row["split"]
            if part == "test" and not args.test:
                continue
            label = int(row["label"])
            paths = row["paths"].split(";")
            video[part].append((paths, label - 2 if 2 <= label <= 6 else 5, [[-1, -1]] * len(paths)))
        assert not args.test or len(video["test"]) == 637
        images = {}
    else:
        base = args.data
        video = splits(base, args.manifest, args.test)
        images = {}
        for part in video:
            f = args.manifest / "static_test.csv" if part == "test" else base / f"manifests/hospital_static/images/{part}.csv"
            images[part] = [([r["image_relative_path"]], int(r["class_id"]), [[-1, -1]]) for r in read(f) if r["classification20_mask"] == "1"]
        assert not args.test or len(images["test"]) == 415

    def loader(cases, training, mode):
        batch = args.video_batch if mode == "video" else 4 * args.video_batch
        return DataLoader(Cases(cases, base, 224, frames if mode == "video" else 1, training),
                          batch_size=batch, shuffle=training, num_workers=2, collate_fn=pack, pin_memory=True)

    def forward(batch, mode):
        x, y, _, valid = batch
        n = frames if mode == "video" else 1
        take = torch.arange(n)[None].minimum(valid.sum(1)[:, None] - 1)
        x = x[torch.arange(len(x))[:, None], take].permute(0, 2, 1, 3, 4).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.method == "omnimae":
                logits = net(x if mode == "video" else x[:, :, 0])
            elif args.method == "omnivore":
                logits = net(x, input_type=mode)
            else:
                logits = net(x, mode)
        logits = logits.float()
        if args.domain == "ev9v":
            logits = torch.cat([logits[:, 2:7], logits[:, unmapped].logsumexp(1, keepdim=True)], 1)
        return logits, y.cuda(non_blocking=True)

    @torch.inference_mode()
    def assess(cases, mode):
        net.eval()
        targets, probs = [], []
        for batch in loader(cases, False, mode):
            z, y = forward(batch, mode)
            targets.extend(y.tolist())
            probs.extend(z.softmax(1).tolist())
        p = np.array(probs)
        return dict(acc=float((p.argmax(1) == targets).mean()), targets=targets, probabilities=probs,
                    nll=float(-np.log(np.maximum(p[np.arange(len(targets)),targets], 1e-12)).mean()))

    if args.test:
        net.load_state_dict(torch.load(output / "locked.pt", weights_only=True))
        result = {"video": assess(video["test"], "video")}
        if images:
            result["static"] = assess(images["test"], "image")
            result["handheld_direct"] = assess(collect_handheld(base), "video")
        write_json(output / "test.json", result)
        return
    train = loader(video["train"], True, "video")
    image_train = loader(images["train"], True, "image") if images else None
    lr = 0.00005 if images else 0.00007
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.02)
    accumulate = max(1, math.ceil(8 / args.video_batch))
    class_weight = None
    if not images:
        counts = np.bincount([v[1] for v in video["train"]], minlength=6)
        class_weight = torch.tensor(np.maximum(counts, 1) ** (-.35), dtype=torch.float32, device="cuda")
    best = (-1, -math.inf)
    trace = []
    for ep in range(args.epochs):
        net.train()
        image_iter = iter(image_train) if images else None
        optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(train):
            n_micro = min(accumulate, len(train) - (index // accumulate) * accumulate)
            z, y = forward(batch, "video")
            (F.cross_entropy(z, y, weight=class_weight) / (n_micro * (2 if images else 1))).backward()
            if images:
                image_batch = next(image_iter, None)
                if image_batch is None:
                    image_iter = iter(image_train)
                    image_batch = next(image_iter)
                zi, yi = forward(image_batch, "image")
                (F.cross_entropy(zi, yi) / (2 * n_micro)).backward()
            if (index + 1) % accumulate == 0 or index + 1 == len(train):
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if index == 0:
                print("training", args.method, args.domain, ep + 1, flush=True)
        val = assess(video["val"], "video")
        key = (val["acc"], -val["nll"])
        trace.append(dict(epoch=ep+1, acc=key[0], nll=-key[1]))
        if key > best:
            best = key
            torch.save(net.state_dict(), output / "locked.tmp")
            os.replace(output / "locked.tmp", output / "locked.pt")
        write_json(output / "validation.json", dict(method=args.method, seed=args.seed, best=best, history=trace, sampled_video_frames=frames))
        print(trace[-1], flush=True)


if __name__ == "__main__":
    main()

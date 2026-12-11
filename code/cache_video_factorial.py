"""Cache native RepViT maps once per paired seed for the three-factor hospital experiment."""
import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from run_baselines import transform
from run_unfrozen_video_ladder import Ladder


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def video_records(data, work, split, all_training_frames=False):
    selected = {r["video_sha256"]: int(r["class_id"]) for r in rows(work / "video_test.csv")} if split == "test" else {}
    frames = defaultdict(dict)
    grades = {}
    for name in (("test", "challenge_test") if split == "test" else (split,)):
        folder = data / "manifests" / "merged" / name
        for r in rows(folder / "frames.csv"):
            vid, idx = r["video_sha256"], int(r["frame_index"])
            if split != "test" or vid in selected:
                old = frames[vid].setdefault(idx, (r["image_relative_path"], int(r["class_id"])))
                if old[0] != r["image_relative_path"]:
                    raise ValueError(f"Conflicting file paths for {vid}/{idx}")
        score_file = folder / "scores_stride20.csv"
        if score_file.exists():
            for r in rows(score_file):
                grades[r["video_sha256"], int(r["frame_index"])] = [
                    int(r[f"{d}_score_0_4"]) if r.get(f"{d}_mask") == "1" else -1
                    for d in ("quality", "structure")
                ]
    ids, labels, lengths, all_paths, indices, scores = [], [], [], [], [], []
    for vid, group in sorted(frames.items()):
        classes = {y for _, y in group.values()}
        if split != "test" and len(classes) != 1:
            continue
        sorted_ids = sorted(group)
        if split == "train" and not all_training_frames:

            uniform = np.linspace(0, len(sorted_ids)-1, min(16, len(sorted_ids))).round().astype(int)
            annotated = {idx for idx in sorted_ids if max(grades.get((vid, idx), [-1, -1])) >= 0}
            sorted_ids = sorted(annotated | {sorted_ids[j] for j in uniform})
        ids.append(vid)
        labels.append(selected[vid] if split == "test" else next(iter(classes)))
        lengths.append(len(sorted_ids))
        all_paths.extend(group[j][0] for j in sorted_ids)
        indices.extend(sorted_ids)
        scores.extend(grades.get((vid, j), [-1, -1]) for j in sorted_ids)
    if split == "test":
        assert set(selected) == set(ids) and len(ids) == 91
    return all_paths, dict(ids=ids, labels=torch.tensor(labels), lengths=torch.tensor(lengths),
                           indices=torch.tensor(indices), scores=torch.tensor(scores, dtype=torch.int8))


class Files(Dataset):
    def __init__(self, data, paths):
        self.root, self.paths = data, paths
        self.prep = transform(160, False)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.root / self.paths[index]) as im:
            im.draft("RGB", (188, 188))
            return self.prep(im.convert("RGB"))


@torch.inference_mode()
def extract(rep, data, paths, workers):
    fs, zs = [], []
    loader = DataLoader(Files(data, paths), batch_size=48, num_workers=workers, pin_memory=True)
    for x in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = rep.forward_features(x.cuda(non_blocking=True))
            z = rep.forward_head(f)
        fs.append(F.adaptive_avg_pool2d(f.float(), 2).flatten(1).half().cpu())
        zs.append(z.float().cpu())
    return torch.cat(fs), torch.cat(zs)


def main():
    p = argparse.ArgumentParser(__doc__)
    for name in ("data", "work", "init", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--parts", nargs="+", default=["train", "static", "val"], choices=["train","val","static","test"])
    args = p.parse_args()
    directory = args.output / str(args.seed)
    directory.mkdir(exist_ok=True, parents=True)
    ck = args.work / f"s0_seed{args.seed}_lr0.00025_px160" / "locked.pt"
    ck_hash = file_hash(ck)
    net = Ladder(args.init, 0, .65).cuda().eval()
    net.load_state_dict(torch.load(ck, weights_only=True, map_location="cpu"))
    net.requires_grad_(False)
    for part in args.parts:
        target = directory / f"cache_{part}.pt"
        if target.exists():
            continue
        if part == "static":
            image_rows = [r for r in rows(args.data / "manifests/hospital_static/images/train.csv")
                          if r["classification20_mask"] == "1"]
            paths = [r["image_relative_path"] for r in image_rows]
            meta = dict(labels=torch.tensor([int(r["class_id"]) for r in image_rows]),
                        ids=[r["image_sha256"] for r in image_rows])
        else:
            paths, meta = video_records(args.data, args.work, part)
        f, z = extract(net.rep, args.data, paths, args.workers)
        meta.update(features=f, logits=z, checkpoint_sha256=ck_hash, split=part,
                    video_test_manifest_sha256=file_hash(args.work / "video_test.csv"))
        partial = target.with_suffix(".partial")
        torch.save(meta, partial)
        partial.replace(target)
        print(args.seed, part, len(meta["ids"]), len(f), flush=True)


if __name__ == "__main__":
    main()

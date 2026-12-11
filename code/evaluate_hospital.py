import os
"""Recompute the hospital main result or run inference with the original checkpoints."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RUNS = (20261222, 20261223)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def score(report, labels):
    ids = report["ids"]
    if len(ids) != len(set(ids)) or set(ids) != set(labels):
        raise ValueError("Prediction IDs do not match the locked hospital cohort.")
    actual = np.array([labels[item] for item in ids])
    p = np.asarray(report["probabilities"], dtype=float)
    if p.shape != (len(ids), 20) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Expected finite, nonnegative probabilities for 20 classes.")
    if not np.allclose(p.sum(axis=1), 1) or not np.array_equal(actual, report["targets"]):
        raise ValueError("Invalid probabilities or targets inconsistent with the test manifest.")
    pred = p.argmax(axis=1)
    if not np.array_equal(pred, report["predictions"]):
        raise ValueError("Predicted classes do not match probability argmax.")
    classes = np.unique(actual)
    f1, recall, auc = [], [], []
    for label in classes:
        positive = actual == label
        predicted = pred == label
        correct = np.count_nonzero(positive & predicted)
        f1.append(2 * correct / (positive.sum() + predicted.sum()))
        recall.append(correct / positive.sum())
        if positive.any() and (~positive).any():
            differences = p[positive, label, None] - p[None, ~positive, label]
            auc.append(np.mean((differences > 0) + 0.5 * (differences == 0)))
    return {
        "correct": int(np.sum(actual == pred)),
        "count": len(actual),
        "accuracy_pct": float(100 * np.mean(actual == pred)),
        "macro_f1_pct": float(100 * np.mean(f1)),
        "macro_auroc": float(np.mean(auc)),
        "macro_recall_pct": float(100 * np.mean(recall)),
    }


def infer(frames_root, checkpoint, reference, labels, *, verify_predictions=True):
    import os

    import torch

    os.environ["DSA_COMBINE"] = "mean"
    from train_hospital import Network, eval_video, loader

    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != reference["checkpoint_sha256"]:
        raise ValueError(f"Unexpected checkpoint for run {reference['seed']}.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The original evaluation requires a CUDA GPU with BF16 support.")

    groups = defaultdict(list)
    for frame in read_csv(Path(os.environ["MIDL_EVALUATION_MANIFESTS"]) / "frames.csv"):
        groups[frame["video_id"]].append(frame)
    cases = []
    for item in reference["ids"]:
        frames = sorted(groups[item], key=lambda frame: int(frame["frame_index"]))
        paths = [frame["image_relative_path"] for frame in frames]
        if not (Path(frames_root) / "frames").is_dir():
            paths = [path.removeprefix("frames/") for path in paths]
        annotations = [
            [
                int(frame[f"{attribute}_score_0_4"]) if frame[f"{attribute}_mask"] == "1" else -1
                for attribute in ("quality", "structure")
            ]
            for frame in frames
        ]
        cases.append((paths, labels[item], annotations))
    mask = reference["mask"]
    model = Network(None, mask[:3], reference["seed"], "repvit_m0_9", mask[3:]).cuda()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    frame_limit = reference.get("test_frames", 0)
    report = eval_video(model, loader(cases, frames_root, reference["seed"] + 4, False, frame_limit, 1, 0), details=True)
    report["ids"] = reference["ids"]
    if verify_predictions and report["predictions"] != reference["predictions"]:
        raise ValueError(f"Predictions differ from the archive for run {reference['seed']}.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, help="Directory containing the original SEED.pt files.")
    parser.add_argument("--frames-root", type=Path, help="Dataset root containing video directories or the legacy frames directory.")
    args = parser.parse_args()
    if (args.checkpoints is None) != (args.frames_root is None):
        parser.error("--checkpoints and --frames-root must be supplied together.")
    labels = {row["video_id"]: int(row["class_id"]) for row in read_csv(Path(os.environ["MIDL_EVALUATION_MANIFESTS"]) / "videos.csv")}
    if len(labels) != 91:
        raise ValueError("Expected 91 hospital test videos.")
    runs = {}
    for seed in RUNS:
        reference = json.loads((ROOT / "results" / f"{seed}.json").read_text(encoding="utf-8"))
        report = reference
        if args.checkpoints is not None:
            report = infer(args.frames_root, args.checkpoints / f"{seed}.pt", reference, labels)
        runs[seed] = score(report, labels)
    keys = ("accuracy_pct", "macro_f1_pct", "macro_auroc", "macro_recall_pct")
    aggregate = {}
    for key in keys:
        values = [row[key] for row in runs.values()]
        aggregate[key] = {"mean": float(np.mean(values)), "sample_sd": float(np.std(values, ddof=1))}
    print(json.dumps({"runs": runs, "aggregate": aggregate}, indent=2))


if __name__ == "__main__":
    main()

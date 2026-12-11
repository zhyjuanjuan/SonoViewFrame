"""Evaluate the same-canvas hospital ROI mask with a fixed checkpoint."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reproduction", type=Path)
    parser.add_argument("masked_frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    root = args.reproduction.resolve()
    sys.path.insert(0, str(root))
    import torch
    from evaluate_hospital import infer, read_csv, score

    torch.set_num_threads(2)
    ids = {row["video_id"]: int(row["class_id"]) for row in read_csv(root / "videos.csv")}
    baseline = json.loads((root / "results" / f"{args.seed}.json").read_text())
    report = infer(args.masked_frames, root / "checkpoints" / f"{args.seed}.pt",
                   baseline, ids, verify_predictions=False)
    truth = np.asarray(baseline["targets"])
    original = np.asarray(baseline["predictions"]) == truth
    changed = np.asarray(report["predictions"]) == truth
    record = {
        "metrics": score(report, ids),
        "correct_to_wrong": int(np.sum(original & ~changed)),
        "wrong_to_correct": int(np.sum(~original & changed)),
        "correctness_delta": (changed.astype(int) - original.astype(int)).tolist(),
        "predictions": report["predictions"],
        "probabilities": report["probabilities"],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"masked_{args.seed}.json").write_text(json.dumps(record, indent=2))
    print(args.seed, record["metrics"], flush=True)


if __name__ == "__main__":
    main()

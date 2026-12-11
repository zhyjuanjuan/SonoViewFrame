"""Compare ranking rules on identical predicted frames and jointly labeled candidates."""
import argparse
import json
import os
from pathlib import Path

import torch

def compare(predicted, doctor, frame_indices):
    valid = (doctor >= 0).all(dim=1)
    positions = valid.nonzero().flatten()
    if len(positions) < 2:
        return None
    labels = doctor[positions] + 1
    candidates = predicted[positions]
    reference = labels.float().mean(dim=1)
    result = {"count": len(positions), "has_oracle_gap": bool(reference.min() < reference.max())}
    for rule in ("min", "mean"):
        if rule == "min":
            score = candidates.amin(dim=1)
            tied = (score == score.max()).nonzero().flatten()
            chosen = int(tied[candidates[tied].mean(dim=1).argmax()])
        else:
            chosen = int(candidates.mean(dim=1).argmax())
        result[rule] = {
            "frame": frame_indices[int(positions[chosen])],
            "doctor_scores": labels[chosen].tolist(),
            "predicted_scores": candidates[chosen].tolist(),
            "oracle_hit": bool(reference[chosen] == reference.max()),
            "regret": float(reference.max() - reference[chosen]),
            "doctor_both_5": bool((labels[chosen] == 5).all()),
        }
    return result

def main():
    from train import Network, clinical_sources, loader
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("initializer", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ["DSA_COMBINE"] = "mean"
    checkpoint = args.work / "results" / "mean" / str(args.seed) / "11101" / "selected.pt"
    network = Network(args.initializer, "111", args.seed, "repvit_m0_9", "01").cuda().eval()
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    cases, ids, _, indices = clinical_sources(args.data, args.work, "test")
    stream = loader(cases, args.data, args.seed + 4, False, 0, 1, 2)
    results = []
    with torch.inference_mode():
        for (x, _, scores, mask), video, index in zip(stream, ids, indices, strict=True):
            _, ordinal = network.video(x.cuda(), mask.cuda())
            expected = 1 + ordinal[0, :len(index)].sigmoid().sum(dim=-1).cpu()
            row = compare(expected, scores[0, :len(index)], index)
            if row is not None:
                results.append({"id": video, **row})
    out = checkpoint.parent / "recommendation_min_vs_mean.json"
    out.write_text(json.dumps({"seed": args.seed, "cohort_n": len(ids), "cases": results}, indent=2))

if __name__ == "__main__":
    main()

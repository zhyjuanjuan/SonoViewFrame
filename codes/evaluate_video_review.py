"""Evaluate frozen checkpoints on full Hospital clips and doctor-rated frames."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from torch.nn import functional as F
from torch.utils.data import DataLoader

from handheld_video_output import handheld_output
from run_unfrozen_video_ladder import Cases, Ladder, pack, splits


def heldout_calibration(val):
    logits = torch.stack([r[0] for r in val])
    targets = torch.tensor([r[2] for r in val])
    temp = minimize_scalar(lambda t: F.cross_entropy(logits / t, targets).item(),
                           bounds=(.05, 10), method="bounded").x
    score, eligible, correct = [], [], []
    for _, ordinal, _, labels in val:
        keep = (labels >= 0).all(1)
        probs = ordinal[keep].softmax(-1)
        score.extend(probs[..., 4].amin(-1).tolist())
        eligible.extend((probs.argmax(-1) == 4).all(-1).tolist())
        correct.extend((labels[keep] == 4).all(1).tolist())
    score, eligible, correct = map(np.asarray, (score, eligible, correct))
    options = []
    for threshold in np.r_[np.linspace(.35, .95, 61), .99]:
        selected = eligible & (score >= threshold)
        n = np.count_nonzero(selected)
        if n >= 20 and correct[selected].mean() >= .90:
            options.append((int(n), float(threshold), float(correct[selected].mean())))
    return float(temp), list(max(options) if options else (0, 1., 0.)), len(score)


def score_metrics(truths, expected, predicted):
    table = np.zeros((5, 5), dtype=int)
    np.add.at(table, (truths, predicted), 1)
    w = np.square(np.arange(5)[:, None] - np.arange(5)[None, :])
    chance = np.outer(table.sum(1), table.sum(0)) / len(truths)
    denom = (w * chance).sum()
    rho = spearmanr(truths, expected).statistic if len(np.unique(expected)) > 1 and len(np.unique(truths)) > 1 else None
    return dict(n=len(truths), mae_expected_score=float(abs(truths-expected).mean()),
                exact_grade_agreement=float((truths == predicted).mean()),
                quadratic_weighted_kappa=float(1 - (w*table).sum()/denom) if denom else None,
                spearman_r=None if rho is None else float(rho), confusion_true_rows_predicted_columns=table.tolist())


def score_case(idx, one, t, threshold):
    z, ordinal, target, refs = one
    a = handheld_output(z, ordinal, temperature=t)
    g = handheld_output(z, ordinal, temperature=t, min_full_probability=threshold)
    pos, guarded_pos = a["recommended_position"], g["recommended_position"]
    valid = (refs >= 0).all(1)
    q = a["recommended_frame"]
    result = dict(case=idx, correct=a["predicted_class"] == target, confidence=a["classification_confidence"],
                  full_score=a["full_score_rule_met"], position=pos, grade_q=q["quality"], grade_s=q["structure"],
                  chosen_annotated=bool(valid[pos]), chosen_reference_full=bool((refs[pos] == 4).all()),
                  annotated_full_frame_exists=bool((refs == 4).all(1).any()),
                  guarded_full_score=g["full_score_rule_met"], guarded_position=guarded_pos,
                  guarded_quality=g["recommended_frame"]["quality"], guarded_structure=g["recommended_frame"]["structure"],
                  guarded_chosen_annotated=bool(valid[guarded_pos]),
                  guarded_chosen_reference_full=bool((refs[guarded_pos] == 4).all()),
                  guarded_full_score_support=g["recommended_frame"]["full_score_support"])
    rated = torch.where(valid)[0]
    if len(rated) >= 2:
        expected_q = (ordinal[rated, 0].softmax(-1)*torch.arange(5)).sum(-1)
        grade = refs[rated].amin(1)
        best_grade = int(grade.max())
        center = int((rated - (len(refs)-1)/2).abs().argmin())
        q_top = int(expected_q.argmax())

        selected = handheld_output(z, ordinal[rated], temperature=t, min_full_probability=threshold)
        top = selected["recommended_position"]
        result["rank_on_doubly_annotated_candidates"] = dict(
            n=len(rated), best_physician_min_grade_1_5=best_grade+1,
            recommended_physician_min_grade_1_5=int(grade[top])+1,
            selection_top1_with_ties=bool(grade[top] == best_grade),
            quality_only_top1_with_ties=bool(grade[q_top] == best_grade),
            center_top1_with_ties=bool(grade[center] == best_grade),
            uniform_expected_top1_with_ties=float((grade == best_grade).float().mean()),
            physician_grade_regret=float(best_grade-int(grade[top])))
    return result


def save_seed(work, seed, val, test):
    temp, thresholds, validation_frames = heldout_calibration(val)
    results = [score_case(i, row, temp, thresholds[1]) for i, row in enumerate(test)]
    fields = {}
    for dim, key in enumerate(("image_quality", "structure_completeness")):
        refs = torch.cat([row[3][:, dim] for row in test])
        probs = torch.cat([row[1][:, dim] for row in test]).softmax(-1)
        valid = refs >= 0
        fields[key] = score_metrics(refs[valid].numpy(), (probs[valid]*torch.arange(5)).sum(-1).numpy(),
                                    probs[valid].argmax(-1).numpy())
    payload = dict(seed=seed, temperature=temp, validation_gate=thresholds, paired_validation_frames=validation_frames,
                   score_agreement=fields, results=results)
    folder = work/f"s3_seed{seed}_lr0.00025_px160"

    known = folder/"handheld_guard_audit.json"
    if known.exists():
        previous = json.loads(known.read_text())
        if not np.allclose(previous["validation_gate"], thresholds, atol=1e-5):
            raise ValueError("Saved validation threshold changed for " + str(seed))
        for old, new in zip(previous["results"], results, strict=True):
            for key in ("case", "correct", "position", "full_score", "guarded_full_score",
                        "guarded_chosen_annotated", "guarded_chosen_reference_full"):
                if new[key] != old[key]:
                    raise ValueError(f"Saved record changed at {seed}/{new['case']}/{key}")
    temp_path = folder/"clinical_fullframe.json.tmp"
    temp_path.write_text(json.dumps(payload, allow_nan=False, indent=2))
    os.replace(temp_path, folder/"clinical_fullframe.json")
    print("finished", seed, "gate", thresholds, "videos", len(test), flush=True)


@torch.inference_mode()
def infer(args):
    groups = splits(args.data, args.work, True)
    models = {}
    for seed in args.seeds:
        folder = args.work/f"s3_seed{seed}_lr0.00025_px160"
        if (folder/"clinical_fullframe.json").exists():
            continue
        if not (folder/"locked.pt").is_file():
            print("checkpoint absent", seed, flush=True)
            continue
        model = Ladder(args.init, 3, .65).cuda().eval()
        model.load_state_dict(torch.load(folder/"locked.pt", weights_only=True, map_location="cpu"))
        models[seed] = model
    if not models:
        print("All requested audits already exist.", flush=True)
        return
    cache = {}
    print("scoring", list(models), "on", len(groups["val"]), "validation and", len(groups["test"]), "test videos", flush=True)
    for split in ("val", "test"):
        cases = Cases(groups[split], args.data, 160, 0, False)
        cache[split] = {seed: [] for seed in models}
        for i, (x, y, r, m) in enumerate(DataLoader(cases, batch_size=1, num_workers=2, prefetch_factor=1, collate_fn=pack)):
            x, m = x.cuda(), m.cuda()
            for seed, model in models.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z, o, _ = model(x, m)
                cache[split][seed].append((z[0].float().cpu(), o[0].float().cpu(), int(y[0]), r[0]))
            if (i+1) % 10 == 0:
                print(split, i+1, "/", len(cases), flush=True)
    for seed in models:
        save_seed(args.work, seed, cache["val"][seed], cache["test"][seed])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("init", type=Path)
    p.add_argument("seeds", type=int, nargs="+")
    torch.set_num_threads(1)
    infer(p.parse_args())

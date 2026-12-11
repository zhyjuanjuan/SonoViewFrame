import os
"""Recompute locked hospital comparisons from archived video probabilities."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from evaluate_hospital import ROOT, infer, read_csv, score


def summarize(group):
    measures = ("accuracy_pct", "macro_f1_pct", "macro_auroc", "macro_recall_pct")
    return {measure: (mean(run[measure] for run in group), stdev(run[measure] for run in group))
            for measure in measures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("comparison", "all_retained_ablation", "eight_frame_sampling_check"),
                        default="comparison")
    parser.add_argument("--frames-root", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.frames_root is None) != (args.checkpoints is None):
        parser.error("--frames-root and --checkpoints must be supplied together.")
    if args.checkpoints is not None and args.group == "comparison":
        parser.error("Use evaluate_hospital.py to replay the main checkpoints. Baseline checkpoints are separate.")

    labels = {row["video_id"]: int(row["class_id"]) for row in read_csv(Path(os.environ["MIDL_EVALUATION_MANIFESTS"]) / "videos.csv")}
    results = []
    folders = {
        "comparison": "results/hospital_benchmark_predictions",
        "all_retained_ablation": "supplementary/hospital_ablation_all_frames_replay",
        "eight_frame_sampling_check": "supplementary/hospital_ablation_8frame_sampling_check",
    }
    for directory in sorted((ROOT / folders[args.group]).iterdir()):
        runs = []
        for path in sorted(directory.glob("*.json")):
            reference = json.loads(path.read_text(encoding="utf-8"))
            report = reference
            if args.checkpoints is not None:
                checkpoint = args.checkpoints / directory.name / (path.stem + ".pt")
                report = infer(args.frames_root, checkpoint, reference, labels)
            runs.append(score(report, labels))
        report = {"setting": directory.name, "runs": len(runs)}
        for measure, (avg, sd) in summarize(runs).items():
            report[measure] = avg
            report[measure + "_sd"] = sd
        results.append(report)
    if args.output is not None:
        with args.output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

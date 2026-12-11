"""Summarize matched runs on the locked hospital video test set."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent / "results"
SEEDS = (20261222, 20261223, 20261224)
pairs = []
seed_results = []
reference = None
for seed in SEEDS:
    reports = {}
    for method in ("min", "mean"):
        path = ROOT / method / str(seed) / "11101" / "test.json"
        reports[method] = json.loads(path.read_text(encoding="utf-8"))
    baseline, comparison = reports["min"], reports["mean"]
    key = (baseline["ids"], baseline["targets"], baseline["video_test_manifest_sha256"])
    assert len(set(key[0])) == len(key[1]) == 91
    assert key == (comparison["ids"], comparison["targets"], comparison["video_test_manifest_sha256"])
    if reference is None:
        reference = key
    assert key == reference
    target = np.asarray(key[1])
    correct = {m: np.asarray(reports[m]["predictions"]) == target for m in reports}
    delta = correct["min"].astype(int) - correct["mean"].astype(int)
    pairs.append(delta)
    seed_results.append(dict(seed=seed, min_correct=int(correct["min"].sum()),
                             mean_correct=int(correct["mean"].sum()),
                             min_only=int((delta > 0).sum()), mean_only=int((delta < 0).sum()),
                             min_acc_pp=100 * float(correct["min"].mean()),
                             mean_acc_pp=100 * float(correct["mean"].mean()),
                             delta_pp=100 * float(delta.mean()),
                             min_nll=baseline["nll"], mean_nll=comparison["nll"]))
unit = np.asarray(pairs).mean(axis=0)
rng = np.random.default_rng(1125)
draws = rng.integers(0, len(unit), size=(25000, len(unit)))
interval = (100 * np.quantile(unit[draws].mean(axis=1), [.025, .975])).tolist()
summary = dict(test_videos=len(unit), mask="11101", unit="source video, averaged across paired seeds",
               manifest_sha256=reference[2], seeds=seed_results,
               mean_min_acc_pp=float(np.mean([v["min_acc_pp"] for v in seed_results])),
               mean_mean_acc_pp=float(np.mean([v["mean_acc_pp"] for v in seed_results])),
               min_minus_mean_pp=100 * float(unit.mean()), paired_bootstrap_95_ci_pp=interval)
(ROOT.parent / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
with (ROOT.parent / "paired_results.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=seed_results[0].keys())
    writer.writeheader()
    writer.writerows(seed_results)
print(json.dumps(summary, indent=2))

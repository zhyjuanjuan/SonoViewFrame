"""Recompute case-level review and calibration evidence from locked video predictions."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def gate(rows, guarded=False):
    flag = "guarded_full_score" if guarded else "full_score"
    prefix = "guarded_" if guarded else ""
    passed = [r for r in rows if r[flag]]
    annotated = [r for r in passed if r[prefix + "chosen_annotated"]]
    counts = Counter(r["case"] for r in passed)
    stats = {
        "video_seed_evaluations": len(rows),
        "passes": len(passed),
        "incorrect_class_among_passes": sum(not r["correct"] for r in passed),
        "passes_with_two_doctor_scores": len(annotated),
        "passes_confirmed_dual_full": sum(r[prefix + "chosen_reference_full"] for r in annotated),
        "distinct_videos_passing_in_at_least_one_seed": len(counts),
        "distinct_videos_with_verified_passes": len({r["case"] for r in annotated}),
        "passing_seed_count_distribution_across_videos": dict(sorted(
            Counter(counts[r] for r in {row["case"] for row in rows}).items())),
    }
    if not guarded or all("guarded_position" in r for r in annotated):
        unique = {}
        for r in annotated:
            key = r["case"], r[prefix + "position"]
            full = r[prefix + "chosen_reference_full"]
            if key in unique and unique[key] != full:
                raise ValueError("Physician labels disagree for the same test frame across seeds")
            unique[key] = full
        stats["distinct_verified_video_frames"] = len(unique)
        stats["distinct_verified_video_frames_confirmed_dual_full"] = sum(unique.values())
    return stats


def calibration(probs, target):
    n = len(target)
    confidence = probs.max(1)
    correct = probs.argmax(1) == target
    right = int(correct.sum())
    ranks = rankdata(confidence)
    roc = (ranks[correct].sum() - right * (right + 1) / 2) / (right * (n - right)) if 0 < right < n else None
    groups = np.minimum((10 * confidence).astype(int), 9)
    ece = sum(abs((confidence[groups == i] - correct[groups == i]).sum()) / n for i in range(10))
    p = probs[np.arange(n), target]
    nll = -np.log(np.clip(p, 1e-15, 1))
    brier = np.square(probs).sum(1) - 2 * p + 1
    return ({
        "acc": float(correct.mean()), "correctness_auroc": None if roc is None else float(roc),
        "mean_top1_confidence_correct": float(confidence[correct].mean()),
        "mean_top1_confidence_wrong": float(confidence[~correct].mean()),
        "ece_10_equal_width": float(ece), "multiclass_nll": float(nll.mean()),
        "multiclass_brier_sum_over_classes": float(brier.mean())
    }, (nll, brier))


def summarize(files, guarded):
    seeds = set()
    results = []
    targets = None
    available = None
    metrics = []
    deltas = []
    ranked = []
    for file in files:
        audit = read(file)
        seed = audit["seed"]
        if seed in seeds:
            raise ValueError(f"Repeated training seed {seed}, check architecture/config glob")
        seeds.add(seed)
        current = audit["results"]
        test = read(file.with_name("test.json"))["video"]
        y = np.asarray(test["targets"])
        if [r["case"] for r in current] != list(range(len(y))):
            raise ValueError("Case order does not match locked inference")
        reference = [r["annotated_full_frame_exists"] for r in current]
        if targets is not None and (not np.array_equal(targets, y) or available != reference):
            raise ValueError("Test case order differs between seeds")
        targets, available = y, reference
        p = np.array(test["probabilities"], dtype=float)
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5)
        np.testing.assert_array_equal(p.argmax(1), test["predictions"])
        np.testing.assert_array_equal(p.argmax(1) == y, [r["correct"] for r in current])
        raw, losses_raw = calibration(p, y)
        t = float(audit["temperature"])
        scaled = p ** (1.0 / t)
        scaled /= scaled.sum(1, keepdims=True)
        np.testing.assert_allclose(scaled.max(1), [r["confidence"] for r in current], atol=2e-5)
        fitted, losses_fitted = calibration(scaled, y)
        delta = np.array(losses_fitted) - np.array(losses_raw)
        deltas.append(delta)
        results.extend(current)
        entry = {"seed": seed, "temperature": t, "review": gate(current, guarded),
                 "raw": raw, "temperature_scaled": fitted}
        if guarded:
            support, threshold, ppv = audit["validation_gate"]
            entry["validation_frame_gate"] = {
                "eligible_frame_labels": audit["paired_validation_frames"],
                "accepted_frame_labels": support, "threshold": threshold, "observed_ppv": ppv if support else None,
                "fitted": bool(support),
            }
        if "score_agreement" in audit:
            entry["test_frame_score_agreement"] = audit["score_agreement"]
        ranks = [r["rank_on_doubly_annotated_candidates"] for r in current if "rank_on_doubly_annotated_candidates" in r]
        if ranks:
            ranked.append({r["case"]: r["rank_on_doubly_annotated_candidates"] for r in current
                           if "rank_on_doubly_annotated_candidates" in r})
            entry["ranking_on_doubly_annotated_candidates"] = {"videos": len(ranks), **{
                k: float(np.mean([item[k] for item in ranks])) for k in (
                    "selection_top1_with_ties", "quality_only_top1_with_ties", "center_top1_with_ties",
                    "uniform_expected_top1_with_ties", "physician_grade_regret"
                )
            }}
        metrics.append(entry)
    mean_across_seeds = {
        mode: {k: float(np.mean([entry[mode][k] for entry in metrics])) for k in metrics[0][mode]}
        for mode in ("raw", "temperature_scaled")
    }

    casewise = np.mean(np.stack(deltas), axis=0)
    rng = np.random.default_rng(20261122)
    boot_indices = rng.integers(0, len(targets), size=(5000, len(targets)))
    interval = np.quantile(casewise[:, boot_indices].mean(2), [0.025, 0.975], axis=1)
    summary = {
        "test_videos": len(targets),
        "test_videos_with_any_recorded_physician_dual_full_frame": sum(available),
        "seeds": sorted(seeds), "review": gate(results, guarded),
        "metrics_mean_across_seeds": mean_across_seeds,
        "paired_calibration_loss_difference_per_video_bootstrap_95pct": {
            name: {"delta": float(casewise[i].mean()), "interval": interval[:, i].tolist()}
            for i, name in enumerate(["multiclass_nll", "multiclass_brier_sum_over_classes"])
        },
        "per_seed": metrics,
    }
    if ranked:
        cases = sorted(ranked[0])
        if not all(sorted(item) == cases for item in ranked):
            raise ValueError("Ranking comparisons used different case sets")
        alternatives = ["center_top1_with_ties", "quality_only_top1_with_ties", "uniform_expected_top1_with_ties"]
        alternatives_by_case = np.array([
            [[float(seed[c]["selection_top1_with_ties"]) - float(seed[c][alt]) for c in cases]
             for alt in alternatives] for seed in ranked
        ]).mean(0)
        replicate_draws = np.random.default_rng(20261122).integers(0, len(cases), size=(5000, len(cases)))
        intervals = np.quantile(alternatives_by_case[:, replicate_draws].mean(2), [.025, .975], axis=1)
        summary["ranking_top1_difference_per_video_bootstrap_95pct"] = {
            "videos_with_at_least_two_paired_frame_labels": len(cases),
            "contributing_seeds": len(ranked),
            "versus": {alt: {"delta": float(alternatives_by_case[j].mean()), "interval": intervals[:, j].tolist()}
                       for j, alt in enumerate(alternatives)}
        }
    return summary


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def trace_recommendations(files, locked_manifest, dataset, trace_file, guarded_files=()):
    cases = sorted(csv_rows(locked_manifest), key=lambda r: r["video_sha256"])
    ids = {r["video_sha256"] for r in cases}
    frames, scores = defaultdict(dict), {}
    for split in ("test", "challenge_test"):
        folder = dataset / "manifests" / "merged" / split
        for row in csv_rows(folder / "frames.csv"):
            vid = row["video_sha256"]
            if vid in ids:
                frames[vid][int(row["frame_index"])] = row
        if (folder / "scores_stride20.csv").is_file():
            for row in csv_rows(folder / "scores_stride20.csv"):
                if row["video_sha256"] in ids:
                    scores[row["video_sha256"], int(row["frame_index"])] = tuple(
                        int(row[f"{name}_score_0_4"]) + 1 if row[f"{name}_mask"] == "1" else None
                        for name in ("quality", "structure")
                    )
    if set(frames) != ids or len(cases) != len(ids):
        raise ValueError("Frame inventory does not match locked test manifest")
    rows = []
    for file, policy in [(f, "modal_dual_full") for f in files] + [
        (f, "validation_guard") for f in guarded_files if f.name == "clinical_fullframe.json"
    ]:
        audit = read(file)
        test = read(file.with_name("test.json"))["video"]
        np.testing.assert_array_equal(test["targets"], [int(case["class_id"]) for case in cases])
        prefix = "guarded_" if policy == "validation_guard" else ""
        for i, row in enumerate(audit["results"]):
            vid = cases[i]["video_sha256"]
            pos = row[prefix + "position"]
            frame_index = sorted(frames[vid])[pos]
            quality, structure = scores.get((vid, frame_index), (None, None))
            both = quality is not None and structure is not None
            if both != row[prefix + "chosen_annotated"] or (quality == structure == 5) != row[prefix + "chosen_reference_full"]:
                raise ValueError(f"Source scores disagree at {vid}/{frame_index}")
            pixels = frames[vid][frame_index]["image_relative_path"]
            if not (dataset / pixels).is_file():
                raise FileNotFoundError(dataset / pixels)
            rows.append({
                "policy": policy, "seed": audit["seed"], "video_sha256": vid, "frame_index": frame_index,
                "relative_image_path": pixels, "true_class_id": cases[i]["class_id"],
                "predicted_class_id": test["predictions"][i], "class_confidence": row["confidence"],
                "predicted_quality_1_5": row["guarded_quality" if prefix else "grade_q"],
                "predicted_structure_1_5": row["guarded_structure" if prefix else "grade_s"],
                "physician_quality_1_5": quality, "physician_structure_1_5": structure,
                "entered_doctor_review": int(row[prefix + "full_score"]),
            })
    with trace_file.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    blind_file = trace_file.with_name("clinical_blinded_review_index.csv")
    images = sorted({r["relative_image_path"] for r in rows if r["physician_quality_1_5"] is None
                     or r["physician_structure_1_5"] is None}, key=lambda image: sha256(image.encode()).digest())
    with blind_file.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["blinded_case_id", "relative_image_path"])
        writer.writerows((sha256(image.encode()).hexdigest()[:16], image) for image in images)
    reviewed = {key for key, value in scores.items() if None not in value}
    weak_grade = defaultdict(list)
    for (vid, _), pair in scores.items():
        if None not in pair:
            weak_grade[vid].append(min(pair))
    informative = {i for i, case in enumerate(cases) if len(set(weak_grade[case["video_sha256"]])) >= 2}
    selected = [row["rank_on_doubly_annotated_candidates"] for file in guarded_files if file.name == "clinical_fullframe.json"
                for row in read(file)["results"] if row["case"] in informative]
    known = {part: {r["video_sha256"] for r in csv_rows(dataset/"manifests"/"merged"/part/"videos.csv")}
             for part in ("train", "val")}
    return {
        "doubly_annotated_frames": len(reviewed),
        "videos_with_any_two_doctor_scores": len({vid for vid, _ in reviewed}),
        "rankable_videos_with_multiple_different_physician_min_grades": len(informative),
        "rankable_videos_with_all_annotated_candidates_tied": sum(
            len(v) >= 2 and len(set(v)) == 1 for v in weak_grade.values()),
        "ranking_on_untied_videos_across_available_seeds": {
            k: float(np.mean([r[k] for r in selected])) for k in (
                "selection_top1_with_ties", "center_top1_with_ties", "uniform_expected_top1_with_ties")
        } if selected else None,
        "retained_test_frames": sum(len(x) for x in frames.values()),
        "locked_test_video_count": len(cases),
        "locked_test_video_sha_overlap": {part: len(ids.intersection(values)) for part, values in known.items()},
        "test_patient_identifiers_derived_from_video_sha": sum(
            r["patient_id"].upper() == "PT-VID-" + r["video_sha256"][:16].upper() for r in cases
        ),
        "trace_file": trace_file.name,
        "unique_recommendations_needing_one_or_two_doctor_grades": len(images),
        "blinded_review_index": blind_file.name,
        "recommendations_validated_against_source_scores_and_local_image_files": len(rows),
        "trace_policy_seed_evaluation_counts": dict(Counter(r["policy"] for r in rows)),
    }


def summarize_new_readout(files):
    records = [read(path) for path in files]
    reference = records[0]
    for record in records:
        for k in ("training_label_counts", "validation_label_counts", "validation_videos_including_any_score",
                  "training_videos_including_any_score"):
            if record[k] != reference[k]:
                raise ValueError("New readout evaluated on different training or validation cases")
    summary = {"fitted_on": "train", "evaluated_on": "validation",
               "readout": "Four threshold decisions per dimension on frozen 96-D frame features.",
               "seeds": [r["seed"] for r in records], **{
                   k: reference[k] for k in ("training_label_counts", "validation_label_counts",
                                             "validation_videos_including_any_score", "training_videos_including_any_score")
               }}
    for model in ("native", "ordinal"):
        scores = {
            label: {
                name: float(np.mean([r[model]["scores"][label][name] for r in records]))
                for name in ("exact_grade_agreement", "quadratic_weighted_kappa", "mae_expected_score", "spearman_r")
            } for label in ("image_quality", "structure_completeness")
        }
        summary[model] = {
            "scores": scores,
            "ranking_means": {key: float(np.mean([r[model]["ranking_means"][key] for r in records]))
                              for key in reference[model]["ranking_means"]},
        }
        if all("dual_full_annotation_counts" in r[model] for r in records):
            summary[model]["dual_full_counts_across_video_seed_repetitions"] = {
                key: sum(r[model]["dual_full_annotation_counts"][key] for r in records)
                for key in reference[model]["dual_full_annotation_counts"]
            }
    ids = [d["case"] for d in reference["ordinal"]["ranking"]]
    scores = {mode: [] for mode in ("ordinal", "native", "center")}
    for r in records:
        for mode in ("ordinal", "native"):
            items = r[mode]["ranking"]
            if [d["case"] for d in items] != ids:
                raise ValueError("Validation ranking cohort order changed between heads")
            scores[mode].append([d["hits"] for d in items])
        scores["center"].append([d["center"] for d in r["native"]["ranking"]])
    indices = np.random.default_rng(20261122).integers(0, len(ids), (5000, len(ids)))
    comparison = {}
    for mode in ("native", "center"):
        delta = np.mean(scores["ordinal"], axis=0) - np.mean(scores[mode], axis=0)
        comparison[mode] = {"delta": float(delta.mean()), "bootstrap95": np.quantile(
            delta[indices].mean(1), [.025, .975]).tolist()}
    summary["validation_rankable_videos"] = len(ids)
    summary["paired_best_frame_hit_rate_difference"] = comparison
    return summary


def summarize_locked_readout_test(files, dataset, manifest):
    records = [read(f) for f in files]
    cases = sorted(csv_rows(manifest), key=lambda x: x["video_sha256"])
    rows_by_video = defaultdict(dict)
    scores = {}
    for part in ("test", "challenge_test"):
        folder = dataset/"manifests"/"merged"/part
        for r in csv_rows(folder/"frames.csv"):
            rows_by_video[r["video_sha256"]][int(r["frame_index"])] = r["image_relative_path"]
        if (folder/"scores_stride20.csv").is_file():
            for r in csv_rows(folder/"scores_stride20.csv"):
                scores[r["video_sha256"], int(r["frame_index"])] = tuple(
                    int(r[f"{d}_score_0_4"])+1 if r[f"{d}_mask"] == "1" else None for d in ("quality", "structure")
                )
    summary = dict(seeds=[r["seed"] for r in records], video_count=len(cases),
                   frame_score_means={key: {metric: float(np.mean([r["scores"][key][metric] for r in records]))
                                    for metric in ("quadratic_weighted_kappa", "exact_grade_agreement", "mae_expected_score", "spearman_r")}
                                 for key in ("image_quality", "structure_completeness")})
    summary["validation_support_gates"] = dict((r["seed"], r["validation_gate"]) for r in records)
    rank_ids = [q["case"] for q in records[0]["ranking"]]
    paired = []
    verified_rows = []
    for file, record in zip(files, records, strict=True):
        if sha256(file.with_name("ordinal_readout.npz").read_bytes()).hexdigest() != record["learned_head_sha256"]:
            raise ValueError("Local trained head differs from the tested artifact")
        if len(record["decisions"]) != len(cases) or [q["case"] for q in record["ranking"]] != rank_ids:
            raise ValueError("Locked test case order changed")
        paired.append([float(q["hits"]) - float(q["center"]) for q in record["ranking"]])
        for case, decision in zip(cases, record["decisions"], strict=True):
            vid = case["video_sha256"]
            for policy in ("no_guard", "validation_guard"):
                d = decision[policy]
                frame_index = sorted(rows_by_video[vid])[d["position"]]
                source = scores.get((vid, frame_index), (None, None))
                if source != (d["physician_quality"], d["physician_structure"]):
                    raise ValueError("Test set physician labels changed")
                rel = rows_by_video[vid][frame_index]
                if not (dataset/rel).exists():
                    raise ValueError("Selected frame image missing")
                verified_rows.append(dict(seed=record["seed"], policy=policy, video_sha256=vid, frame_index=frame_index,
                                          image_relative_path=rel, class_correct=decision["class_correct"], **d))
    delta = np.mean(paired, axis=0)
    indices = np.random.default_rng(20261122).integers(0, len(delta), (5000, len(delta)))
    summary["ranking_means"] = {k: float(np.mean([r["ranking_means"][k] for r in records]))
                                for k in records[0]["ranking_means"]}
    summary["rankable_videos"] = len(delta)
    summary["hit_rate_delta_vs_center"] = dict(delta=float(delta.mean()), bootstrap95=np.quantile(
        delta[indices].mean(1), [.025,.975]).tolist())
    for policy in ("no_guard", "validation_guard"):
        all_rows = [r for r in verified_rows if r["policy"] == policy]
        passed = [r for r in all_rows if r["passed"]]
        rated = [r for r in passed if None not in (r["physician_quality"], r["physician_structure"])]
        known = {(r["video_sha256"], r["frame_index"]): r for r in rated}
        summary[policy] = dict(
            video_seed_evaluations=len(all_rows), passed=len(passed), unique_videos_passing=len({r["video_sha256"] for r in passed}),
            wrong_class_among_passes=sum(not r["class_correct"] for r in passed),
            passed_with_two_ratings=len(rated), doctor_confirmed_double_full=sum(
                r["physician_quality"] == r["physician_structure"] == 5 for r in rated),
            unique_double_rated_passed_frames=len(known), unique_doctor_confirmed_full=sum(
                r["physician_quality"] == r["physician_structure"] == 5 for r in known.values()))
    trace_file = manifest.with_name("clinical_ordinal_test_recommendations.csv")
    with trace_file.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=verified_rows[0].keys())
        writer.writeheader()
        writer.writerows(verified_rows)
    summary["trace"] = trace_file.name
    needs_review = sorted({r["image_relative_path"] for r in verified_rows if r["policy"] == "validation_guard"
                           and r["passed"] and None in (r["physician_quality"], r["physician_structure"])},
                          key=lambda image: sha256(image.encode()).digest())
    blinded = manifest.with_name("clinical_ordinal_guard_review_blinded.csv")
    with blinded.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["blinded_case_id", "relative_image_path"])
        writer.writerows((sha256(image.encode()).hexdigest()[:16], image) for image in needs_review)
    summary["guard_passes_requiring_double_grades"] = dict(distinct_frames=len(needs_review), blinded_index=blinded.name)
    summary["native_and_readout_use_identical_classification_logits"] = True
    return summary


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    fixed = sorted(args.root.glob("s3_seed*_lr0.00025_px160/handheld_audit.json"))
    guard = []
    for model in sorted(args.root.glob("s3_seed*_lr0.00025_px160")):
        candidates = [model/"clinical_fullframe.json", model/"handheld_guard_audit.json"]
        selected = next((path for path in candidates if path.is_file()), None)
        if selected is not None:
            guard.append(selected)
    if not fixed or not guard:
        raise FileNotFoundError("Expected saved, locked full-model hospital inference audits")
    summary = {
        "cohort": "Hospital video test. Case indices follow sorted video SHA identifiers in splits().",
        "original_rule_and_8_frame_validation_temperature": summarize(fixed, False),
        "guarded_rule_and_all_frame_validation_temperature": summarize(guard, True),
        "limitations": [
            "The same test videos are evaluated for every seed. Resampling units are videos.",
            "The 10-bin ECE and correctness AUROC are computed per seed, then averaged.",
            "Doctor confirmation uses both ordinal labels on the exact recommended frame.",
            "Missing physician scores are excluded from confirmation counts; missing is not a failed grade.",
            "The support threshold was fitted on annotated validation frames; inference selects a frame per video.",
            "This is a retrospective Hospital video audit. The software threshold requires separate Handheld validation.",
        ],
    }
    if args.dataset:
        summary["source_trace"] = trace_recommendations(
            fixed, args.root / "video_test.csv", args.dataset, args.out.with_name("clinical_recommended_frames.csv"), guard
        )
    readouts = sorted(args.root.glob("s3_seed*_lr0.00025_px160/ordinal_readout_validation.json"))
    if readouts:
        summary["new_training_fitted_ordinal_readout_validation_only"] = summarize_new_readout(readouts)
    locked = sorted(args.root.glob("s3_seed*_lr0.00025_px160/ordinal_readout_test.json"))
    if locked and args.dataset:
        summary["locked_ordinal_readout_hospital_test"] = summarize_locked_readout_test(
            locked, args.dataset, args.root / "video_test.csv")
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

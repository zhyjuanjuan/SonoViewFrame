"""Fit the same two extra validation candidates for all four EV9V adaptation runs."""
import os
import argparse
import json
import subprocess
import sys
from pathlib import Path

from statistics import mean

ROOT = Path(os.environ.get("MIDL_VENDOR_ROOT", "vendors"))
WORK = Path(os.environ.get("MIDL_MANIFEST_ROOT", "manifests"))
WEIGHTS = Path(os.environ.get("MIDL_INITIALIZERS", "weights"))
SEEDS = (20261222, 20261223)


def config_output(arch, seed, lr):
    if lr == ".00007":
        return ROOT / "ev9v_paired" / arch / str(seed)
    if arch == "repvit_m0_9":
        return ROOT / "ev9v_validation_screen" / f"{seed}_{lr}"
    return ROOT / "ev9v_matched_screen" / arch / f"{seed}_{lr}"


def execute(arch, seed, lr, test):
    out = config_output(arch, seed, lr)
    args = [sys.executable, "-u", str(WORK / "adapt_current_ev9v.py"), str(ROOT / "ev9v_five_view"),
            str(WEIGHTS / (arch + ".safetensors")), str(WORK / f"ev9v_init_{arch}_{seed}.pt"), str(out),
            "--arch", arch, "--seed", str(seed), "--lr", lr]
    if arch != "repvit_m0_9":
        args.append("--native")
    if lr != ".00007":
        args += ["--epochs", "12", "--balance-power", ".15"]
    if test:
        args.append("--final-test")
    subprocess.run(args, check=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("arch")
    args = parser.parse_args()
    options = [".00007", ".00004", ".00015"]
    results = {}
    for lr in options:
        val = []
        for seed in SEEDS:
            out = config_output(args.arch, seed, lr)
            vf = out / "validation.json"
            needed = 8 if lr == ".00007" else 12
            if not (vf.is_file() and len(json.loads(vf.read_text())["history"]) == needed):
                execute(args.arch, seed, lr, False)
            val.append(json.loads(vf.read_text())["best"])
        results[lr] = [mean(row[i] for row in val) for i in (0, 1)]
    selected = max(options, key=results.get)
    dest = ROOT / "ev9v_matched_selection" / args.arch
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "selection.json").write_text(json.dumps(dict(selected_lr=selected, paired_validation=results), indent=2))
    for seed in SEEDS:
        test = config_output(args.arch, seed, selected) / "test.json"
        if not test.exists():
            execute(args.arch, seed, selected, True)
        copy = dest / f"seed_{seed}.json"
        copy.write_bytes(test.read_bytes())


if __name__ == "__main__":
    main()

"""Run all three training modes over one or more random splits and compare them.

    python -m src.compare --seeds 42 7 123

With a small test set one run is noisy, so each seed gives a different stratified
split and the summary reports the mean and spread across seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .train import DEFAULT_ARCH, DEFAULT_DATA, parse_args, run

MODES = ["scratch", "linear_probe", "finetune"]
LABELS = {"scratch": "From scratch\n(random weights)",
          "linear_probe": "Linear probe\n(frozen backbone)",
          "finetune": "Full fine-tuning"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--arch", default=DEFAULT_ARCH)
    ap.add_argument("--epochs", type=int, default=None,
                    help="Same epoch count for every mode. By default each mode uses its own (see train.MODE_DEFAULTS).")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {m: [] for m in MODES}
    for seed in args.seeds:
        for mode in MODES:
            print(f"\n===== {mode} | seed {seed} =====")
            run_dir = out / mode if seed == args.seeds[0] else out / "extra_seeds" / f"{mode}_seed{seed}"
            argv = ["--data", args.data, "--arch", args.arch, "--mode", mode, "--seed", str(seed), "--out", str(run_dir)]
            if args.epochs is not None:
                argv += ["--epochs", str(args.epochs)]
            if mode == "scratch" or seed != args.seeds[0]:
                argv += ["--no-gradcam"]
            results[mode].append(run(parse_args(argv)))

    def stat(mode, key):
        vals = np.array([r[key] for r in results[mode]])
        return vals.mean(), vals.std()

    n = len(args.seeds)
    rows = [f"| Mode | Trainable params | Test accuracy (mean ± sd, {n} splits) | Test macro-F1 (mean ± sd) |",
            "|---|---|---|---|"]
    for mode in MODES:
        r0 = results[mode][0]
        acc, acc_sd = stat(mode, "accuracy")
        f1, f1_sd = stat(mode, "macro_f1")
        pct = 100 * r0["trainable_params"] / r0["total_params"]
        rows.append(f"| {LABELS[mode].replace(chr(10), ' ')} | {r0['trainable_params']:,} ({pct:.3g}%) "
                    f"| {acc:.3f} ± {acc_sd:.3f} | {f1:.3f} ± {f1_sd:.3f} |")
    table = "\n".join(rows)
    settings = " · ".join(f"{m}: lr {results[m][0]['lr']}, max {results[m][0]['epochs']} epochs" for m in MODES)
    header = (f"Dataset: `{args.data}` · Model: `{args.arch}` · Seeds: {args.seeds} · {settings} · "
              f"Test images per split: {results['finetune'][0]['test_images']}")
    (out / "summary.md").write_text(f"{header}\n\n{table}\n")
    (out / "summary.json").write_text(json.dumps({"seeds": args.seeds, "runs": results}, indent=2))

    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(MODES))
    for offset, key, label, color in [(-0.18, "accuracy", "Accuracy", "#9aa5b1"), (0.18, "macro_f1", "Macro-F1", "#1f6feb")]:
        means = [stat(m, key)[0] for m in MODES]
        sds = [stat(m, key)[1] for m in MODES]
        ax.bar(x + offset, means, 0.36, yerr=sds, capsize=4, label=label, color=color)
    ax.set_xticks(x, [LABELS[m] for m in MODES])
    ax.set_ylim(0, 1)
    ax.set_ylabel(f"Test score (mean of {n} splits)")
    ax.set_title("Why transfer learning matters on a small dataset")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150)
    print("\n" + header + "\n\n" + table)


if __name__ == "__main__":
    main()

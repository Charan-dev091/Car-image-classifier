"""Run all three training modes and write a comparison table and chart.

    python -m src.compare --epochs 15
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .train import DEFAULT_ARCH, DEFAULT_DATA, parse_args, run

LABELS = {"scratch": "From scratch\n(random weights)",
          "linear_probe": "Linear probe\n(frozen backbone)",
          "finetune": "Full fine-tuning"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--arch", default=DEFAULT_ARCH)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for mode in ["scratch", "linear_probe", "finetune"]:
        print(f"\n===== {mode} =====")
        argv = ["--data", args.data, "--arch", args.arch, "--mode", mode, "--epochs", str(args.epochs),
                "--seed", str(args.seed), "--out", str(out / mode)]
        if mode == "scratch":
            argv += ["--no-gradcam"]
        results[mode] = run(parse_args(argv))

    rows = ["| Mode | Trainable params | Test accuracy | Test macro-F1 |", "|---|---|---|---|"]
    for mode, m in results.items():
        rows.append(f"| {LABELS[mode].replace(chr(10), ' ')} | {m['trainable_params']:,} "
                    f"({100 * m['trainable_params'] / m['total_params']:.2g}%) | {m['accuracy']:.3f} | {m['macro_f1']:.3f} |")
    table = "\n".join(rows)
    (out / "summary.md").write_text(f"Dataset: `{args.data}` · Model: `{args.arch}` · Seed: {args.seed}\n\n{table}\n")
    (out / "summary.json").write_text(json.dumps(results, indent=2))

    fig, ax = plt.subplots(figsize=(7, 3.8))
    modes = list(results)
    x = range(len(modes))
    ax.bar([i - 0.18 for i in x], [results[m]["accuracy"] for m in modes], 0.36, label="Accuracy", color="#9aa5b1")
    ax.bar([i + 0.18 for i in x], [results[m]["macro_f1"] for m in modes], 0.36, label="Macro-F1", color="#1f6feb")
    ax.set_xticks(list(x), [LABELS[m] for m in modes])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test score")
    ax.set_title("Why transfer learning matters on a small dataset")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150)
    print("\n" + table)


if __name__ == "__main__":
    main()

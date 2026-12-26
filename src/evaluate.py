"""Evaluate a trained model on the test set: metrics, confusion matrix, Grad-CAM examples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from .data import ImageDataset, build_transforms, load_splits, open_image
from .gradcam import grad_cam, overlay


@torch.no_grad()
def predict_all(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ys, preds, probs = [], [], []
    for x, y in loader:
        p = model(x.to(device)).softmax(1).cpu()
        ys.append(y)
        preds.append(p.argmax(1))
        probs.append(p)
    return torch.cat(ys).numpy(), torch.cat(preds).numpy(), torch.cat(probs).numpy()


def save_confusion_matrix(y_true, y_pred, classes, path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(1.1 * len(classes) + 2, 1.1 * len(classes) + 1.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_gradcam_grid(model, items, classes, eval_tf, device, path: Path, n: int = 8) -> None:
    n = min(n, len(items))
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.9 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (img, label) in zip(axes.flat, items[:n]):
        pil = open_image(img)
        x = eval_tf(pil).unsqueeze(0).to(device)
        cam, pred = grad_cam(model, x)
        size = x.shape[-1]
        ax.imshow(overlay(pil.resize((size, size)), cam))
        ok = "✓" if pred == label else "✗"
        ax.set_title(f"{ok} true: {classes[label]}\npred: {classes[pred]}", fontsize=9,
                     color="green" if pred == label else "red")
    fig.suptitle("Grad-CAM: where the model looked", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(model, splits, meta: dict, out_dir: Path, device, batch_size: int = 32, gradcam: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    _, eval_tf = build_transforms(meta["img_size"], meta["mean"], meta["std"])
    loader = DataLoader(ImageDataset(splits.test, eval_tf), batch_size=batch_size)
    y, pred, _ = predict_all(model, loader, device)
    classes = splits.classes

    metrics = {
        "mode": meta["mode"],
        "arch": meta["arch"],
        "test_images": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=range(len(classes)), zero_division=0)),
        "per_class": classification_report(y, pred, labels=range(len(classes)), target_names=classes,
                                           output_dict=True, zero_division=0),
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "classification_report.txt").write_text(
        classification_report(y, pred, labels=range(len(classes)), target_names=classes, zero_division=0))
    save_confusion_matrix(y, pred, classes, out_dir / "confusion_matrix.png",
                          f"{meta['mode']} — test accuracy {metrics['accuracy']:.2f}")
    if gradcam:
        try:
            save_gradcam_grid(model, splits.test, classes, eval_tf, device, out_dir / "gradcam.png")
        except ValueError as e:  # non-CNN backbone
            print(f"Skipping Grad-CAM: {e}")
    return metrics


def main() -> None:
    from .predict import load_checkpoint

    ap = argparse.ArgumentParser(description="Evaluate a saved checkpoint on the test split.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default=None, help="Defaults to the dataset used in training.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(args.checkpoint, device)
    splits = load_splits(args.data or meta["data"], meta.get("val_frac", 0.2), meta.get("test_frac", 0.2),
                         meta["seed"], meta.get("use_given_splits", False))
    out = Path(args.out or Path(args.checkpoint).parent)
    m = evaluate(model, splits, meta, out, device)
    print(f"accuracy={m['accuracy']:.3f}  macro_f1={m['macro_f1']:.3f}  ->  {out}")


if __name__ == "__main__":
    main()

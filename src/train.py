"""Train an image classifier for car-damage types.

Example:
    python -m src.train --mode finetune
    python -m src.train --mode linear_probe
    python -m src.train --mode scratch
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .data import ImageDataset, build_transforms, class_weights, load_splits
from .evaluate import evaluate, predict_all
from .model import count_trainable, create_model, param_groups

DEFAULT_DATA = "tahaman/DamageCarDataset"
DEFAULT_ARCH = "efficientnet_b0.ra_in1k"

# A frozen backbone leaves only a small linear head to train. With ~6 batches per epoch it
# needs a higher learning rate and many more steps than full fine-tuning to converge.
MODE_DEFAULTS = {
    "linear_probe": {"lr": 1e-2, "epochs": 50, "patience": 15},
    "finetune":     {"lr": 1e-3, "epochs": 15, "patience": 5},
    "scratch":      {"lr": 1e-3, "epochs": 15, "patience": 5},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA, help="Hugging Face dataset name or local folder of class subfolders")
    ap.add_argument("--arch", default=DEFAULT_ARCH, help="Any timm model name")
    ap.add_argument("--mode", default="finetune", choices=["linear_probe", "finetune", "scratch"])
    ap.add_argument("--epochs", type=int, default=None, help="Default depends on --mode (see MODE_DEFAULTS)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="Default depends on --mode (see MODE_DEFAULTS)")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--patience", type=int, default=None, help="Early stopping patience in epochs; default depends on --mode")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--use-given-splits", action="store_true",
                    help="Keep the dataset's own train/test splits instead of re-splitting stratified by class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None, help="Output folder (default: runs/<mode>)")
    ap.add_argument("--no-gradcam", action="store_true")
    args = ap.parse_args(argv)
    for key, value in MODE_DEFAULTS[args.mode].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def run(args) -> dict:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out or f"runs/{args.mode}")
    out.mkdir(parents=True, exist_ok=True)

    splits = load_splits(args.data, args.val_frac, args.test_frac, args.seed, args.use_given_splits)
    print(splits.summary())
    n_classes = len(splits.classes)

    model = create_model(args.arch, n_classes, args.mode).to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    mean, std = list(cfg["mean"]), list(cfg["std"])
    trainable, total = count_trainable(model)
    print(f"lr={args.lr} | epochs={args.epochs} | patience={args.patience}")
    print(f"{args.arch} | mode={args.mode} | trainable params {trainable:,} of {total:,} "
          f"({100 * trainable / total:.3g}%) | device={device}")

    train_tf, eval_tf = build_transforms(args.img_size, mean, std)
    train_dl = DataLoader(ImageDataset(splits.train, train_tf), batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, drop_last=len(splits.train) > args.batch_size)
    val_dl = DataLoader(ImageDataset(splits.val, eval_tf), batch_size=args.batch_size, num_workers=args.workers)

    criterion = nn.CrossEntropyLoss(weight=class_weights(splits.train, n_classes).to(device), label_smoothing=0.1)
    optimizer = torch.optim.AdamW(param_groups(model, args.lr, args.mode), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    meta = {"arch": args.arch, "mode": args.mode, "classes": splits.classes, "img_size": args.img_size,
            "mean": mean, "std": std, "data": args.data, "seed": args.seed, "lr": args.lr, "epochs": args.epochs,
            "val_frac": args.val_frac, "test_frac": args.test_frac, "use_given_splits": args.use_given_splits}
    history, best_f1, best_epoch, stale = [], -1.0, 0, 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        if args.mode == "linear_probe":
            model.eval()                       # keep frozen BatchNorm statistics fixed
            model.get_classifier().train()
        running, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item() * len(y)
            seen += len(y)
        scheduler.step()

        yv, pv, _ = predict_all(model, val_dl, device)
        val_acc = float((yv == pv).mean())
        val_f1 = float(f1_score(yv, pv, average="macro", labels=range(n_classes), zero_division=0))
        history.append({"epoch": epoch, "train_loss": running / max(seen, 1), "val_acc": val_acc, "val_macro_f1": val_f1})
        print(f"epoch {epoch:2d}  loss {running / max(seen, 1):.3f}  val_acc {val_acc:.3f}  "
              f"val_f1 {val_f1:.3f}  ({time.time() - t0:.0f}s)")

        if val_f1 > best_f1:                   # keep the best model on validation, not the last one
            best_f1, best_epoch, stale = val_f1, epoch, 0
            torch.save({"state_dict": model.state_dict(), "meta": meta}, out / "best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping: no validation improvement for {args.patience} epochs.")
                break

    (out / "history.json").write_text(json.dumps(history, indent=2))
    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["state_dict"])
    print(f"Best validation macro-F1 {best_f1:.3f} at epoch {best_epoch}. Evaluating on the test set...")
    metrics = evaluate(model, splits, meta, out, device, args.batch_size, gradcam=not args.no_gradcam)
    metrics.update({"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "lr": args.lr, "epochs": args.epochs,
                    "trainable_params": trainable, "total_params": total})
    (out / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"TEST  accuracy {metrics['accuracy']:.3f}  macro-F1 {metrics['macro_f1']:.3f}  ->  {out}")
    return metrics


if __name__ == "__main__":
    run(parse_args())

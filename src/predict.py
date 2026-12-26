"""Predict the damage type of a single image, optionally saving a Grad-CAM heatmap.

    python -m src.predict --checkpoint results/finetune/best.pt --image my_car.jpg --gradcam heatmap.png
"""
from __future__ import annotations

import argparse

import timm
import torch

from .data import build_transforms, open_image
from .gradcam import grad_cam, overlay


def load_checkpoint(path: str, device) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(path, map_location=device)
    meta = ckpt["meta"]
    model = timm.create_model(meta["arch"], pretrained=False, num_classes=len(meta["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--gradcam", default=None, help="Optional path to save a heatmap overlay")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(args.checkpoint, device)
    _, eval_tf = build_transforms(meta["img_size"], meta["mean"], meta["std"])
    pil = open_image(args.image)
    x = eval_tf(pil).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = model(x).softmax(1)[0].cpu()
    top = probs.topk(min(args.top, len(probs)))
    for p, i in zip(top.values, top.indices):
        print(f"{meta['classes'][i]:20s} {p:.1%}")

    if args.gradcam:
        cam, _ = grad_cam(model, x)
        size = x.shape[-1]
        overlay(pil.resize((size, size)), cam).save(args.gradcam)
        print(f"Grad-CAM saved to {args.gradcam}")


if __name__ == "__main__":
    main()

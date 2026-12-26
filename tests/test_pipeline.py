"""Fast end-to-end tests on a tiny synthetic dataset (CPU, no downloads).

Pretrained weights are swapped for random ones so the tests run offline.
"""
import json

import numpy as np
import pytest
import timm
import torch
from PIL import Image

from src import model as model_mod
from src.data import _stratified_split, class_weights, load_splits
from src.gradcam import grad_cam
from src.train import parse_args, run

COLORS = {"dent": (200, 40, 40), "scratch": (40, 200, 40), "glass_shatter": (40, 40, 200)}


@pytest.fixture
def toy_folder(tmp_path):
    root = tmp_path / "data"
    rng = np.random.default_rng(0)
    for cls, color in COLORS.items():
        (root / cls).mkdir(parents=True)
        for i in range(10):
            arr = (np.array(color) + rng.integers(-30, 30, (48, 48, 3))).clip(0, 255).astype(np.uint8)
            Image.fromarray(arr).save(root / cls / f"{i}.png")
    return root


@pytest.fixture(autouse=True)
def offline_weights(monkeypatch):
    real = timm.create_model
    monkeypatch.setattr(model_mod.timm, "create_model", lambda name, pretrained=False, **kw: real(name, pretrained=False, **kw))


def test_splits_are_stratified_and_disjoint(toy_folder):
    s = load_splits(str(toy_folder), val_frac=0.2, test_frac=0.2, seed=1)
    assert s.classes == sorted(COLORS)
    assert len(s.train) + len(s.val) + len(s.test) == 30
    for split in (s.val, s.test):
        assert {y for _, y in split} == {0, 1, 2}
    paths = [p for p, _ in s.train + s.val + s.test]
    assert len(paths) == len(set(paths))


def test_stratified_split_keeps_singletons_in_train():
    keep, held = _stratified_split([("a", 0)], 0.5, 0)
    assert keep == [("a", 0)] and held == []


def test_class_weights_upweight_rare_classes():
    w = class_weights([("a", 0)] * 9 + [("b", 1)], 2)
    assert w[1] > w[0]


@pytest.mark.parametrize("mode", ["linear_probe", "finetune", "scratch"])
def test_training_runs_end_to_end(toy_folder, tmp_path, mode):
    out = tmp_path / f"run_{mode}"
    m = run(parse_args(["--data", str(toy_folder), "--arch", "resnet18", "--mode", mode, "--epochs", "2",
                        "--batch-size", "8", "--img-size", "64", "--workers", "0", "--out", str(out)]))
    assert 0.0 <= m["accuracy"] <= 1.0
    for f in ["best.pt", "history.json", "test_metrics.json", "confusion_matrix.png", "gradcam.png"]:
        assert (out / f).exists(), f
    if mode == "linear_probe":
        assert m["trainable_params"] < 0.05 * m["total_params"]
    assert json.loads((out / "test_metrics.json").read_text())["mode"] == mode


def test_folder_loader_ignores_folders_without_images(toy_folder):
    (toy_folder / "notes").mkdir()
    assert "notes" not in load_splits(str(toy_folder)).classes


def test_gradcam_works_with_frozen_backbone():
    net = model_mod.create_model("resnet18", 3, "linear_probe")
    cam, _ = grad_cam(net, torch.randn(1, 3, 64, 64))
    assert cam.shape == (64, 64)


def test_gradcam_shape_and_range():
    net = timm.create_model("resnet18", pretrained=False, num_classes=3)
    cam, cls = grad_cam(net, torch.randn(1, 3, 64, 64))
    assert cam.shape == (64, 64) and 0 <= cls < 3
    assert cam.min() >= 0 and cam.max() <= 1


def test_hf_loader_with_string_labels(monkeypatch):
    """Mimics tahaman/DamageCarDataset: columns image_id, label (string), image, description."""
    import datasets

    def fake_load(name):
        rows = lambda n, labels: {
            "image_id": list(range(n)),
            "label": labels,
            "image": [Image.new("RGB", (32, 32), (i * 20, 0, 0)) for i in range(n)],
            "description": ["a car"] * n,
        }
        return datasets.DatasetDict({
            "train": datasets.Dataset.from_dict(rows(12, ["dent", "scratch", "tire flat"] * 4)),
            "test": datasets.Dataset.from_dict(rows(3, ["dent", "scratch", "tire flat"])),
        })

    monkeypatch.setattr(datasets, "load_dataset", fake_load)
    s = load_splits("fake/DamageCarDataset", val_frac=0.2, test_frac=0.2, seed=0)
    assert s.classes == ["dent", "scratch", "tire flat"]
    assert len(s.train) + len(s.val) + len(s.test) == 15
    for split in (s.train, s.val, s.test):
        assert {y for _, y in split} == {0, 1, 2}

    given = load_splits("fake/DamageCarDataset", val_frac=0.25, seed=0, use_given_splits=True)
    assert len(given.test) == 3


def test_resplit_fixes_single_class_test_split(monkeypatch, capsys):
    """Regression test: the real dataset's test split holds only one class."""
    import datasets

    def fake_load(name):
        img = lambda: Image.new("RGB", (32, 32))
        return datasets.DatasetDict({
            "train": datasets.Dataset.from_dict({"image": [img() for _ in range(20)],
                                                 "label": ["dent", "scratch"] * 10}),
            "test": datasets.Dataset.from_dict({"image": [img() for _ in range(5)], "label": ["crack"] * 5}),
        })

    monkeypatch.setattr(datasets, "load_dataset", fake_load)
    load_splits("fake/skewed", use_given_splits=True)
    assert "WARNING: test split has no images of ['dent', 'scratch']" in capsys.readouterr().out

    s = load_splits("fake/skewed", seed=0)
    assert {s.classes[y] for _, y in s.test} == {"crack", "dent", "scratch"}
    assert "WARNING" not in capsys.readouterr().out


def test_cli_predict_and_evaluate(toy_folder, tmp_path, capsys):
    import sys

    from src import evaluate as ev
    from src import predict as pr

    out = tmp_path / "cli_run"
    run(parse_args(["--data", str(toy_folder), "--arch", "resnet18", "--mode", "scratch", "--epochs", "1",
                    "--img-size", "64", "--workers", "0", "--out", str(out)]))
    img = next((toy_folder / "dent").iterdir())

    sys.argv = ["predict", "--checkpoint", str(out / "best.pt"), "--image", str(img), "--gradcam", str(tmp_path / "h.png")]
    pr.main()
    assert (tmp_path / "h.png").exists()
    assert "%" in capsys.readouterr().out

    sys.argv = ["evaluate", "--checkpoint", str(out / "best.pt"), "--out", str(tmp_path / "ev")]
    ev.main()
    assert (tmp_path / "ev" / "confusion_matrix.png").exists()


def test_mode_specific_defaults_and_overrides():
    probe = parse_args(["--mode", "linear_probe"])
    tune = parse_args(["--mode", "finetune"])
    assert probe.lr > tune.lr and probe.epochs > tune.epochs and probe.patience > tune.patience
    custom = parse_args(["--mode", "linear_probe", "--lr", "0.003", "--epochs", "7"])
    assert (custom.lr, custom.epochs, custom.patience) == (0.003, 7, probe.patience)

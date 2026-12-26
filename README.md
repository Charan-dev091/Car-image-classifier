# Car Damage Classifier

Transfer learning for insurance claims triage: a pretrained CNN, fine-tuned to recognize the type of damage in a car photo, with Grad-CAM to show *where* the model looked.

Insurers receive thousands of claim photos. Sorting them by damage type (dent, scratch, broken glass, flat tyre and so on) helps route each claim to the right adjuster and spot claims that need a closer look. This project builds that classifier end to end and asks a practical question: **with only a small labeled dataset, how much does transfer learning help?**

## What it does

- **Compares three training strategies** on the same data and model:
  | Mode | What trains | Why include it |
  |---|---|---|
  | From scratch | Every weight, from random | Baseline without transfer learning |
  | Linear probe | Only a new classifier head; the ImageNet backbone is frozen. Uses a 10× higher learning rate and up to 50 epochs | Cheapest form of transfer learning |
  | Full fine-tuning | Everything, with a 10× smaller learning rate for the backbone | Adapts the pretrained features to car damage |
- **Handles small, imbalanced data:** stratified splits, training-only augmentation, inverse-frequency class weights, label smoothing, early stopping on validation macro-F1, and the best checkpoint (not the last) kept for testing.
- **Reports more than accuracy:** per-class precision, recall and F1, macro-F1, and a confusion matrix, averaged over several random splits because the test set is small.
- **Explains predictions with Grad-CAM**, implemented from scratch, to check the model focuses on the damage rather than background shortcuts.
- **Works with any dataset:** any Hugging Face image dataset with an image and a label column, or a local folder of `class_name/image` files, and any [timm](https://github.com/huggingface/pytorch-image-models) model.

## Results

EfficientNet-B0 on `tahaman/DamageCarDataset`: 6 damage types, 15 epochs and learning rate 1e-3 for every mode, averaged over 3 stratified splits (seeds 42, 7, 123), each with 30 test images (5 per class). Random guessing would score about 0.17.

| Mode | Trainable params | Test accuracy (mean ± sd) | Test macro-F1 (mean ± sd) |
|---|---|---|---|
| From scratch (random weights) | 4,015,234 (100%) | 0.167 ± 0.000 | 0.048 ± 0.000 |
| Linear probe (frozen backbone) | 7,686 (0.191%) | 0.167 ± 0.072 | 0.151 ± 0.055 |
| Full fine-tuning | 4,015,234 (100%) | **0.411 ± 0.031** | **0.390 ± 0.041** |

![Comparison of the three training modes](results/comparison.png)

**What the results show**
- **Training from scratch failed.** With about 90 training images, a randomly initialised network predicted a single class for every image, which is exactly chance level.
- **Full fine-tuning was clearly best,** at roughly 2.5× chance accuracy, consistently across all three splits.
- **The linear probe stayed near chance.** Its training loss stayed high, which suggests the head was under-trained: with ~6 batches per epoch it got fewer than 100 optimizer steps at a learning rate tuned for fine-tuning. The linear probe now has its own settings (learning rate 1e-2, up to 50 epochs, patience 15); rerun the comparison to update this table.
- **Absolute accuracy is modest.** 41% across six visually similar classes from 150 photos is a small-data result, not a production model.

**What Grad-CAM shows**

![Grad-CAM on test images](results/finetune/gradcam.png)

Sometimes the model looks at the damage itself, such as the dent on a front bumper. Often it looks at headlights or wheels instead, which explains confusions such as *crack → lamp broken* and *dent → tire flat*. The model has partly learned **where on the car** damage tends to be, rather than what the damage looks like. More data, tighter crops around the damage, or a detection model would address this.

Per-class reports and confusion matrices for every run are in [`results/`](results/).

## Quick start

**Easiest:** open [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) in Google Colab with a T4 GPU and run all cells.

**Locally:**
```bash
pip install -r requirements.txt
python -m pytest -q tests                 # fast offline tests on synthetic images

python -m src.compare --seeds 42 7 123   # all three modes over 3 splits, writes results/
python -m src.train --mode finetune       # or train a single mode

python -m src.predict --checkpoint results/finetune/best.pt --image car.jpg --gradcam heatmap.png
python -m src.evaluate --checkpoint results/finetune/best.pt
```

Use your own data with `--data path/to/folder` (one subfolder per class) or `--data <huggingface-dataset>`, and another backbone with `--arch convnext_tiny` (any timm CNN supports Grad-CAM).

## Project structure

```
src/
  data.py       loading, stratified splits, augmentation, class weights
  model.py      timm model creation; linear probe / fine-tune / scratch modes
  train.py      training loop with early stopping and checkpointing
  evaluate.py   test metrics, confusion matrix, Grad-CAM grid
  gradcam.py    Grad-CAM implementation and heatmap overlay
  predict.py    single-image prediction CLI
  compare.py    runs all three modes and writes the comparison
tests/          end-to-end tests on synthetic images (no downloads, CPU)
notebooks/      Colab notebook
results/        metrics and figures from your run
```

## Dataset

Default: [`tahaman/DamageCarDataset`](https://huggingface.co/datasets/tahaman/DamageCarDataset) on Hugging Face (Apache-2.0): 150 labeled photos across six damage types (crack, dent, glass shatter, lamp broken, scratch, tire flat).

**The published test split holds only one class (crack),** so scores on it can't measure the other five. The code therefore pools all images and makes its own stratified 60/20/20 train/validation/test split, so every class appears in every split. Use `--use-given-splits` to keep the original split, and the code will warn about any classes it is missing.

## Limitations

- **The dataset is small.** Each test split has about 30 images, so one image moves accuracy by about 3 points. That's why results are averaged over several random splits and reported with their spread.
- **One label per image.** Real claims often show several kinds of damage at once; a production system would use multi-label classification or object detection (for example on [CarDD](https://cardd-ustc.github.io)).
- **Not a claims decision.** A model like this should help route and prioritize claims, with people making the final decision.

## Next steps

- Multi-label or detection models to locate each damaged area
- Estimating severity, not just type, to support repair-cost estimates
- Calibrating confidence scores so low-confidence photos go to a human

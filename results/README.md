Run `python -m src.compare` (or the Colab notebook) to fill this folder with:

- `summary.md` — comparison table of the three training modes
- `comparison.png` — chart of test accuracy and macro-F1
- `<mode>/confusion_matrix.png`, `<mode>/gradcam.png`, `<mode>/test_metrics.json`

Model checkpoints (`*.pt`) are git-ignored because of their size.

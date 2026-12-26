Dataset: `tahaman/DamageCarDataset` · Model: `efficientnet_b0.ra_in1k` · Seeds: [42, 7, 123] · Test images per split: 30

| Mode | Trainable params | Test accuracy (mean ± sd, 3 splits) | Test macro-F1 (mean ± sd) |
|---|---|---|---|
| From scratch (random weights) | 4,015,234 (100%) | 0.167 ± 0.000 | 0.048 ± 0.000 |
| Linear probe (frozen backbone) | 7,686 (0.191%) | 0.167 ± 0.072 | 0.151 ± 0.055 |
| Full fine-tuning | 4,015,234 (100%) | 0.411 ± 0.031 | 0.390 ± 0.041 |

# LightGBM · Self-training

[Experiment overview](../../README.md) · [Notebook](../../Code/model.ipynb) · [All trials](../../Results/cross_validation_results.csv)

## How the classifier works

Histogram-based boosting grows leaves with high loss reduction. Depth limits, shrinkage and regularization constrain the trees.

Efficient nonlinear learner. Rare terms and small labeled folds can lead to unstable leaf estimates.

## How unlabeled data entered the fit

For each fold the model first learned from the labeled training rows. At each iteration it accepted predictions at or above 0.825 confidence and refit on all accepted examples plus the original training rows. A pass with no additions, an empty pool or the cap of 10 rounds ended the loop.

The development refit recorded 10 passes. It assigned 0 Human and 2,943 Bot pseudo-labels, leaving 834 unused. Confidence is not a measured correctness rate.

## Search and selected parameters

Five grouped folds scored 36 SSL configurations including refinement and 30 supervised configurations. Only SSL uses threshold and rounds. The shared text profiles and split rules are described in the [README](../../README.md).

### Random search space

```json
{
  "n_estimators": [
    15,
    30
  ],
  "max_depth": [
    3,
    5
  ],
  "learning_rate": [
    0.1,
    0.25
  ],
  "reg_lambda": [
    1,
    3
  ],
  "class_weight": [
    null,
    "balanced"
  ],
  "profile": [
    "word500",
    "bigram1000",
    "char2000",
    "word5000"
  ],
  "threshold": [
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    0.99
  ],
  "rounds": [
    5,
    10,
    20
  ]
}
```

### Selected configurations

```json
{
  "SSL": {
    "class_weight": null,
    "learning_rate": 0.1,
    "max_depth": 5,
    "n_estimators": 30,
    "profile": "word5000",
    "reg_lambda": 1,
    "rounds": 10,
    "threshold": 0.825
  },
  "Supervised": {
    "reg_lambda": 1,
    "profile": "char2000",
    "n_estimators": 15,
    "max_depth": 3,
    "learning_rate": 0.1,
    "class_weight": null
  }
}
```

## Performance

| Metric | Supervised | Self-training |
|---|---:|---:|
| Development Macro F1 | 0.7611 | 0.7562 |
| Fold SD | 0.0208 | 0.0321 |
| Test Macro F1 | 0.7510 | 0.7583 |
| Accuracy | 0.8845 | 0.8898 |
| Weighted F1 | 0.8702 | 0.8748 |
| ROC AUC | 0.8436 | 0.8352 |
| Bot average precision | 0.9537 | 0.9405 |
| Final fit (s) | 2.363 | 1.764 |
| Batch latency (ms per row) | 0.3936 | 0.1255 |
| Compressed size (KiB) | 49.7 | 94.1 |

The change in held-out Macro F1 was **+0.0073**. This is a paired comparison of tuned procedures on one split. Other hyperparameters may also differ.

| SSL class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Human | 0.8529 | 0.4394 | 0.5800 | 66 |
| Bot | 0.8934 | 0.9841 | 0.9366 | 315 |

The classifier flagged 37 Human submissions and missed 5 Bots under the proxy rules. [Compare all confusion matrices](../images/confusion.png).

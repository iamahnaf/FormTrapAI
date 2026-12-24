# Random Forest · Self-training

[Experiment overview](../../README.md) · [Notebook](../../Code/model.ipynb) · [All trials](../../Results/cross_validation_results.csv)

## How the classifier works

Averages tree probabilities across bootstrap samples and random feature subsets. Depth and minimum leaf size regulate complexity.

Captures interactions among text and numeric signals. Repeated training can be expensive and sparse terms may rarely appear in splits.

## How unlabeled data entered the fit

For each fold the model first learned from the labeled training rows. At each iteration it accepted predictions at or above 0.775 confidence and refit on all accepted examples plus the original training rows. A pass with no additions, an empty pool or the cap of 20 rounds ended the loop.

The development refit recorded 13 passes. It assigned 272 Human and 2,638 Bot pseudo-labels, leaving 867 unused. Confidence is not a measured correctness rate.

## Search and selected parameters

Five grouped folds scored 36 SSL configurations including refinement and 30 supervised configurations. Only SSL uses threshold and rounds. The shared text profiles and split rules are described in the [README](../../README.md).

### Random search space

```json
{
  "n_estimators": [
    20,
    40
  ],
  "max_depth": [
    8,
    16,
    null
  ],
  "min_samples_leaf": [
    1,
    3
  ],
  "max_features": [
    "sqrt",
    "log2"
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
    "max_depth": 16,
    "max_features": "sqrt",
    "min_samples_leaf": 3,
    "n_estimators": 20,
    "profile": "char2000",
    "rounds": 20,
    "threshold": 0.775
  },
  "Supervised": {
    "profile": "char2000",
    "n_estimators": 40,
    "min_samples_leaf": 3,
    "max_features": "sqrt",
    "max_depth": null,
    "class_weight": null
  }
}
```

## Performance

| Metric | Supervised | Self-training |
|---|---:|---:|
| Development Macro F1 | 0.7587 | 0.7582 |
| Fold SD | 0.0272 | 0.0315 |
| Test Macro F1 | 0.7663 | 0.7383 |
| Accuracy | 0.8845 | 0.8688 |
| Weighted F1 | 0.8749 | 0.8591 |
| ROC AUC | 0.8261 | 0.8109 |
| Bot average precision | 0.9513 | 0.9316 |
| Final fit (s) | 2.530 | 7.089 |
| Batch latency (ms per row) | 0.4428 | 0.4278 |
| Compressed size (KiB) | 155.3 | 92.7 |

The change in held-out Macro F1 was **-0.0279**. This is a paired comparison of tuned procedures on one split. Other hyperparameters may also differ.

| SSL class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Human | 0.6739 | 0.4697 | 0.5536 | 66 |
| Bot | 0.8955 | 0.9524 | 0.9231 | 315 |

The classifier flagged 35 Human submissions and missed 15 Bots under the proxy rules. [Compare all confusion matrices](../images/confusion.png).

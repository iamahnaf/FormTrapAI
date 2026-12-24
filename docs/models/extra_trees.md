# Extra Trees · Self-training

[Experiment overview](../../README.md) · [Notebook](../../Code/model.ipynb) · [All trials](../../Results/cross_validation_results.csv)

## How the classifier works

An ensemble averages trees with randomized split thresholds and feature subsets. The number of trees affects variance and storage.

Random splits can reduce variance but small leaves may reinforce mislabeled examples during self-training.

## How unlabeled data entered the fit

For each fold the model first learned from the labeled training rows. At each iteration it accepted predictions at or above 0.750 confidence and refit on all accepted examples plus the original training rows. A pass with no additions, an empty pool or the cap of 10 rounds ended the loop.

The development refit recorded 7 passes. It assigned 969 Human and 2,745 Bot pseudo-labels, leaving 63 unused. Confidence is not a measured correctness rate.

## Search and selected parameters

Five grouped folds scored 30 SSL configurations including refinement and 30 supervised configurations. Only SSL uses threshold and rounds. The shared text profiles and split rules are described in the [README](../../README.md).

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
    "threshold": 0.75,
    "rounds": 10,
    "profile": "word500",
    "n_estimators": 20,
    "min_samples_leaf": 1,
    "max_features": "log2",
    "max_depth": null,
    "class_weight": "balanced"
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
| Development Macro F1 | 0.7566 | 0.7453 |
| Fold SD | 0.0331 | 0.0260 |
| Test Macro F1 | 0.7524 | 0.7247 |
| Accuracy | 0.8740 | 0.8609 |
| Weighted F1 | 0.8658 | 0.8512 |
| ROC AUC | 0.8233 | 0.7733 |
| Bot average precision | 0.9511 | 0.9181 |
| Final fit (s) | 2.281 | 1.993 |
| Batch latency (ms per row) | 0.4319 | 0.1301 |
| Compressed size (KiB) | 248.1 | 675.3 |

The change in held-out Macro F1 was **-0.0278**. This is a paired comparison of tuned procedures on one split. Other hyperparameters may also differ.

| SSL class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Human | 0.6383 | 0.4545 | 0.5310 | 66 |
| Bot | 0.8922 | 0.9460 | 0.9183 | 315 |

The classifier flagged 36 Human submissions and missed 17 Bots under the proxy rules. [Compare all confusion matrices](../images/confusion.png).

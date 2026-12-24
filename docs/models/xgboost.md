# XGBoost · Self-training

[Experiment overview](../../README.md) · [Notebook](../../Code/model.ipynb) · [All trials](../../Results/cross_validation_results.csv)

## How the classifier works

A sequence of histogram-based trees corrects errors from previous rounds. Shrinkage, depth and L2 regularization control complexity. The positive class is Bot.

Can combine short text patterns with numeric signals. Sparse absent values follow learned default branches and confidence may depend on class weighting.

## How unlabeled data entered the fit

For each fold the model first learned from the labeled training rows. At each iteration it accepted predictions at or above 0.900 confidence and refit on all accepted examples plus the original training rows. A pass with no additions, an empty pool or the cap of 10 rounds ended the loop.

The development refit recorded 10 passes. It assigned 8 Human and 2,863 Bot pseudo-labels, leaving 906 unused. Confidence is not a measured correctness rate.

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
  "scale_pos_weight": [
    0.22,
    1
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
    "threshold": 0.9,
    "scale_pos_weight": 1,
    "rounds": 10,
    "reg_lambda": 3,
    "profile": "char2000",
    "n_estimators": 30,
    "max_depth": 3,
    "learning_rate": 0.25
  },
  "Supervised": {
    "scale_pos_weight": 1,
    "reg_lambda": 3,
    "profile": "bigram1000",
    "n_estimators": 30,
    "max_depth": 5,
    "learning_rate": 0.1
  }
}
```

## Performance

| Metric | Supervised | Self-training |
|---|---:|---:|
| Development Macro F1 | 0.7657 | 0.7632 |
| Fold SD | 0.0270 | 0.0363 |
| Test Macro F1 | 0.7623 | 0.7734 |
| Accuracy | 0.8898 | 0.8898 |
| Weighted F1 | 0.8761 | 0.8795 |
| ROC AUC | 0.8636 | 0.8434 |
| Bot average precision | 0.9606 | 0.9443 |
| Final fit (s) | 0.920 | 7.215 |
| Batch latency (ms per row) | 0.1669 | 0.3994 |
| Compressed size (KiB) | 33.7 | 31.2 |

The change in held-out Macro F1 was **+0.0111**. This is a paired comparison of tuned procedures on one split. Other hyperparameters may also differ.

| SSL class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Human | 0.7857 | 0.5000 | 0.6111 | 66 |
| Bot | 0.9027 | 0.9714 | 0.9358 | 315 |

The classifier flagged 33 Human submissions and missed 9 Bots under the proxy rules. [Compare all confusion matrices](../images/confusion.png).

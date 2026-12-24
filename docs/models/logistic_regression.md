# Logistic Regression · Self-training

[Experiment overview](../../README.md) · [Notebook](../../Code/model.ipynb) · [All trials](../../Results/cross_validation_results.csv)

## How the classifier works

A linear log-odds model learns a weight for each term and numeric signal. C controls the inverse penalty strength.

Fast on sparse features and easy to inspect. A linear boundary can miss interactions between length and vocabulary.

## How unlabeled data entered the fit

For each fold the model first learned from the labeled training rows. At each iteration it accepted predictions at or above 0.990 confidence and refit on all accepted examples plus the original training rows. A pass with no additions, an empty pool or the cap of 5 rounds ended the loop.

The development refit recorded 2 passes. It assigned 10 Human and 1 Bot pseudo-labels, leaving 3,766 unused. Confidence is not a measured correctness rate.

## Search and selected parameters

Five grouped folds scored 30 SSL configurations including refinement and 30 supervised configurations. Only SSL uses threshold and rounds. The shared text profiles and split rules are described in the [README](../../README.md).

### Random search space

```json
{
  "C": [
    0.1,
    1,
    10,
    100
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
    "threshold": 0.99,
    "rounds": 5,
    "profile": "bigram1000",
    "class_weight": null,
    "C": 1
  },
  "Supervised": {
    "profile": "word500",
    "class_weight": null,
    "C": 1
  }
}
```

## Performance

| Metric | Supervised | Self-training |
|---|---:|---:|
| Development Macro F1 | 0.7484 | 0.7469 |
| Fold SD | 0.0188 | 0.0197 |
| Test Macro F1 | 0.7383 | 0.7416 |
| Accuracy | 0.8688 | 0.8714 |
| Weighted F1 | 0.8591 | 0.8613 |
| ROC AUC | 0.8379 | 0.8439 |
| Bot average precision | 0.9593 | 0.9624 |
| Final fit (s) | 0.320 | 0.752 |
| Batch latency (ms per row) | 0.1273 | 0.1516 |
| Compressed size (KiB) | 11.0 | 19.5 |

The change in held-out Macro F1 was **+0.0033**. This is a paired comparison of tuned procedures on one split. Other hyperparameters may also differ.

| SSL class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Human | 0.6889 | 0.4697 | 0.5586 | 66 |
| Bot | 0.8958 | 0.9556 | 0.9247 | 315 |

The classifier flagged 35 Human submissions and missed 14 Bots under the proxy rules. [Compare all confusion matrices](../images/confusion.png).

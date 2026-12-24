# Linear SVM · Self-training

[Experiment overview](../../README.md) · [Notebook](../../Code/model.ipynb) · [All trials](../../Results/cross_validation_results.csv)

## How the classifier works

A maximum-margin classifier separates sparse vectors. Three grouped internal folds supply scores for sigmoid calibration. C trades margin width against training errors.

Often effective with rare terms. The calibration step costs additional fits and its probabilities may drift on later messages.

## How unlabeled data entered the fit

For each fold the model first learned from the labeled training rows. At each iteration it accepted predictions at or above 0.990 confidence and refit on all accepted examples plus the original training rows. A pass with no additions, an empty pool or the cap of 20 rounds ended the loop.

The development refit recorded 3 passes. It assigned 30 Human and 3 Bot pseudo-labels, leaving 3,744 unused. Confidence is not a measured correctness rate.

## Search and selected parameters

Five grouped folds scored 30 SSL configurations including refinement and 30 supervised configurations. Only SSL uses threshold and rounds. The shared text profiles and split rules are described in the [README](../../README.md).

### Random search space

```json
{
  "C": [
    0.01,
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
    "rounds": 20,
    "profile": "bigram1000",
    "class_weight": null,
    "C": 1
  },
  "Supervised": {
    "profile": "word5000",
    "class_weight": null,
    "C": 0.1
  }
}
```

## Performance

| Metric | Supervised | Self-training |
|---|---:|---:|
| Development Macro F1 | 0.7514 | 0.7425 |
| Fold SD | 0.0296 | 0.0190 |
| Test Macro F1 | 0.7318 | 0.7025 |
| Accuracy | 0.8635 | 0.8530 |
| Weighted F1 | 0.8546 | 0.8408 |
| ROC AUC | 0.8386 | 0.8142 |
| Bot average precision | 0.9578 | 0.9499 |
| Final fit (s) | 0.322 | 0.647 |
| Batch latency (ms per row) | 0.1270 | 0.1563 |
| Compressed size (KiB) | 79.6 | 29.4 |

The change in held-out Macro F1 was **-0.0293**. This is a paired comparison of tuned procedures on one split. Other hyperparameters may also differ.

| SSL class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Human | 0.6136 | 0.4091 | 0.4909 | 66 |
| Bot | 0.8843 | 0.9460 | 0.9141 | 315 |

The classifier flagged 39 Human submissions and missed 17 Bots under the proxy rules. [Compare all confusion matrices](../images/confusion.png).

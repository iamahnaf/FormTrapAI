# SGD · Self-training

[Experiment overview](../../README.md) · [Notebook](../../Code/model.ipynb) · [All trials](../../Results/cross_validation_results.csv)

## How the classifier works

Stochastic updates minimize logistic loss on a sparse feature matrix. Alpha controls regularization and the schedule controls the step size.

Small working memory and short updates suit constrained servers. Extreme score magnitudes can admit too many pseudo-labels.

## How unlabeled data entered the fit

For each fold the model first learned from the labeled training rows. At each iteration it accepted predictions at or above 0.800 confidence and refit on all accepted examples plus the original training rows. A pass with no additions, an empty pool or the cap of 20 rounds ended the loop.

The development refit recorded 3 passes. It assigned 0 Human and 2,438 Bot pseudo-labels, leaving 1,339 unused. Confidence is not a measured correctness rate.

## Search and selected parameters

Five grouped folds scored 30 SSL configurations including refinement and 30 supervised configurations. Only SSL uses threshold and rounds. The shared text profiles and split rules are described in the [README](../../README.md).

### Random search space

```json
{
  "alpha": [
    0.0001,
    0.001,
    0.01
  ],
  "penalty": [
    "l2",
    "l1"
  ],
  "learning_rate": [
    "optimal",
    "adaptive"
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
    "threshold": 0.8,
    "rounds": 20,
    "profile": "char2000",
    "penalty": "l2",
    "learning_rate": "optimal",
    "class_weight": null,
    "alpha": 0.01
  },
  "Supervised": {
    "profile": "word500",
    "penalty": "l1",
    "learning_rate": "adaptive",
    "class_weight": null,
    "alpha": 0.0001
  }
}
```

## Performance

| Metric | Supervised | Self-training |
|---|---:|---:|
| Development Macro F1 | 0.7381 | 0.7446 |
| Fold SD | 0.0213 | 0.0292 |
| Test Macro F1 | 0.7350 | 0.7515 |
| Accuracy | 0.8661 | 0.8819 |
| Weighted F1 | 0.8568 | 0.8691 |
| ROC AUC | 0.8286 | 0.7278 |
| Bot average precision | 0.9544 | 0.8919 |
| Final fit (s) | 0.308 | 2.302 |
| Batch latency (ms per row) | 0.1154 | 0.4133 |
| Compressed size (KiB) | 8.7 | 26.2 |

The change in held-out Macro F1 was **+0.0164**. This is a paired comparison of tuned procedures on one split. Other hyperparameters may also differ.

| SSL class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Human | 0.7692 | 0.4545 | 0.5714 | 66 |
| Bot | 0.8947 | 0.9714 | 0.9315 | 315 |

The classifier flagged 36 Human submissions and missed 9 Bots under the proxy rules. [Compare all confusion matrices](../images/confusion.png).

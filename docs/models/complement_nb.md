# Complement NB · Self-training

[Experiment overview](../../README.md) · [Notebook](../../Code/model.ipynb) · [All trials](../../Results/cross_validation_results.csv)

## How the classifier works

Complement Naive Bayes uses statistics from the opposite class to score each label. Alpha smooths rare terms. Norm controls weight normalization.

Inexpensive with nonnegative sparse inputs. Correlated n-grams can yield overconfident assignments.

## How unlabeled data entered the fit

For each fold the model first learned from the labeled training rows. At each iteration it accepted predictions at or above 0.990 confidence and refit on all accepted examples plus the original training rows. A pass with no additions, an empty pool or the cap of 10 rounds ended the loop.

The development refit recorded 8 passes. It assigned 758 Human and 1,512 Bot pseudo-labels, leaving 1,507 unused. Confidence is not a measured correctness rate.

## Search and selected parameters

Five grouped folds scored 30 SSL configurations including refinement and 30 supervised configurations. Only SSL uses threshold and rounds. The shared text profiles and split rules are described in the [README](../../README.md).

### Random search space

```json
{
  "alpha": [
    0.001,
    0.01,
    0.1,
    0.5,
    1,
    2
  ],
  "norm": [
    true,
    false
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
    "rounds": 10,
    "profile": "word5000",
    "norm": false,
    "alpha": 0.001
  },
  "Supervised": {
    "profile": "char2000",
    "norm": true,
    "alpha": 0.5
  }
}
```

## Performance

| Metric | Supervised | Self-training |
|---|---:|---:|
| Development Macro F1 | 0.7022 | 0.7430 |
| Fold SD | 0.0217 | 0.0310 |
| Test Macro F1 | 0.6324 | 0.7081 |
| Accuracy | 0.7297 | 0.8399 |
| Weighted F1 | 0.7560 | 0.8363 |
| ROC AUC | 0.7572 | 0.7778 |
| Bot average precision | 0.9458 | 0.9241 |
| Final fit (s) | 2.146 | 0.324 |
| Batch latency (ms per row) | 0.3881 | 0.1285 |
| Compressed size (KiB) | 76.5 | 138.3 |

The change in held-out Macro F1 was **+0.0758**. This is a paired comparison of tuned procedures on one split. Other hyperparameters may also differ.

| SSL class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Human | 0.5424 | 0.4848 | 0.5120 | 66 |
| Bot | 0.8944 | 0.9143 | 0.9042 | 315 |

The classifier flagged 34 Human submissions and missed 27 Bots under the proxy rules. [Compare all confusion matrices](../images/confusion.png).

"""Generate English documentation from the same evaluation files as the notebook."""
import ssl_models as s
from ssl_models import pd, json, ROOT, OUT

NOTES = {
    'Logistic Regression': (
        'A linear log-odds model learns a weight for each term and numeric signal. C controls the inverse penalty strength.',
        'Fast on sparse features and easy to inspect. A linear boundary can miss interactions between length and vocabulary.'),
    'Linear SVM': (
        'A maximum-margin classifier separates sparse vectors. Three grouped internal folds supply scores for sigmoid calibration. C trades margin width against training errors.',
        'Often effective with rare terms. The calibration step costs additional fits and its probabilities may drift on later messages.'),
    'SGD': (
        'Stochastic updates minimize logistic loss on a sparse feature matrix. Alpha controls regularization and the schedule controls the step size.',
        'Small working memory and short updates suit constrained servers. Extreme score magnitudes can admit too many pseudo-labels.'),
    'Complement NB': (
        'Complement Naive Bayes uses statistics from the opposite class to score each label. Alpha smooths rare terms. Norm controls weight normalization.',
        'Inexpensive with nonnegative sparse inputs. Correlated n-grams can yield overconfident assignments.'),
    'Random Forest': (
        'Averages tree probabilities across bootstrap samples and random feature subsets. Depth and minimum leaf size regulate complexity.',
        'Captures interactions among text and numeric signals. Repeated training can be expensive and sparse terms may rarely appear in splits.'),
    'Extra Trees': (
        'An ensemble averages trees with randomized split thresholds and feature subsets. The number of trees affects variance and storage.',
        'Random splits can reduce variance but small leaves may reinforce mislabeled examples during self-training.'),
    'XGBoost': (
        'A sequence of histogram-based trees corrects errors from previous rounds. Shrinkage, depth and L2 regularization control complexity. The positive class is Bot.',
        'Can combine short text patterns with numeric signals. Sparse absent values follow learned default branches and confidence may depend on class weighting.'),
    'LightGBM': (
        'Histogram-based boosting grows leaves with high loss reduction. Depth limits, shrinkage and regularization constrain the trees.',
        'Efficient nonlinear learner. Rare terms and small labeled folds can lead to unstable leaf estimates.')
}


def publish():
    directory = ROOT/'docs/models'
    directory.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(OUT/'model_comparison.csv')
    choices = json.loads((OUT/'best_parameters.json').read_text())
    winner = choices['winner']
    logs = pd.read_csv(OUT/'pseudo_labels.csv')
    reports = json.loads((OUT/'classification_reports.json').read_text())
    trials = pd.read_csv(OUT/'cross_validation_results.csv')
    ssl = data[data['mode']=='SSL'].set_index('model').sort_values('cv_f1',ascending=False)
    base = data[data['mode']=='Supervised'].set_index('model')
    lines = []
    for name,row in ssl.iterrows():
        b = base.loc[name]
        delta = row.macro_f1-b.macro_f1
        fname = s.slug(name)+'.md'
        lines.append(f'| [{name}](docs/models/{fname}) | {row.cv_f1:.4f} | {b.macro_f1:.4f} | {row.macro_f1:.4f} | {delta:+.4f} | {int(row.FP)} | {int(row.FN)} |')
        method, caveat = NOTES[name]
        detail = logs[logs.model==name]
        rep = reports[name+' / SSL']
        selected = {mode:choices['parameters'][name+' / '+mode] for mode in ['SSL','Supervised']}
        search = dict(s.SETTINGS[name], profile=s.TEXT, **s.SSL)
        count = len(trials[(trials.model==name)&(trials['mode']=='SSL')])
        text = f"""# {name} · Self-training

[Experiment overview](../../README.md) · [Notebook](../../Code/model.ipynb) · [All trials](../../Results/cross_validation_results.csv)

## How the classifier works

{method}

{caveat}

## How unlabeled data entered the fit

For each fold the model first learned from the labeled training rows. At each iteration it accepted predictions at or above {selected['SSL']['threshold']:.3f} confidence and refit on all accepted examples plus the original training rows. A pass with no additions, an empty pool or the cap of {selected['SSL']['rounds']} rounds ended the loop.

The development refit recorded {len(detail)} passes. It assigned {detail.Human.sum():,} Human and {detail.Bot.sum():,} Bot pseudo-labels, leaving {detail.remaining.iloc[-1]:,} unused. Confidence is not a measured correctness rate.

## Search and selected parameters

Five grouped folds scored {count} SSL configurations including refinement and 30 supervised configurations. Only SSL uses threshold and rounds. The shared text profiles and split rules are described in the [README](../../README.md).

### Random search space

```json
{json.dumps(search,indent=2)}
```

### Selected configurations

```json
{json.dumps(selected,indent=2)}
```

## Performance

| Metric | Supervised | Self-training |
|---|---:|---:|
| Development Macro F1 | {b.cv_f1:.4f} | {row.cv_f1:.4f} |
| Fold SD | {b.cv_sd:.4f} | {row.cv_sd:.4f} |
| Test Macro F1 | {b.macro_f1:.4f} | {row.macro_f1:.4f} |
| Accuracy | {b.accuracy:.4f} | {row.accuracy:.4f} |
| Weighted F1 | {b.weighted_f1:.4f} | {row.weighted_f1:.4f} |
| ROC AUC | {b.roc_auc:.4f} | {row.roc_auc:.4f} |
| Bot average precision | {b.ap:.4f} | {row.ap:.4f} |
| Final fit (s) | {b.fit_s:.3f} | {row.fit_s:.3f} |
| Batch latency (ms per row) | {b.ms_per_row:.4f} | {row.ms_per_row:.4f} |
| Compressed size (KiB) | {b.size_kib:.1f} | {row.size_kib:.1f} |

The change in held-out Macro F1 was **{delta:+.4f}**. This is a paired comparison of tuned procedures on one split. Other hyperparameters may also differ.

| SSL class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
"""
        for label in ['Human','Bot']:
            v = rep[label]
            text += f"| {label} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1-score']:.4f} | {int(v['support'])} |\n"
        text += f"""
The classifier flagged {int(row.FP)} Human submissions and missed {int(row.FN)} Bots under the proxy rules. [Compare all confusion matrices](../images/confusion.png).
"""
        (directory/fname).write_text(text,encoding='utf-8')
    w = ssl.loc[winner]
    accepted = logs[logs.model==winner]
    gains = int((ssl.macro_f1>base.loc[ssl.index].macro_f1).sum())
    strongest = base.macro_f1.idxmax()
    readme = f"""# FormTrapAI

**Detecting abusive web form submissions with semi-supervised learning**

[Notebook](Code/model.ipynb) · [Methodology](#methodology) · [Results](#results) · [Run the experiment](#run-the-experiment) · [Explainable AI](#explainable-ai)

## The problem

A public contact form receives genuine requests alongside automated spam. Letting spam through wastes review time. Blocking a genuine message can cost someone a reply. A useful filter needs to recognize both kinds of mistakes, especially on a server with limited CPU and memory.

Only **1,906 of 5,766 submissions** have a label, and even those labels come from a hidden form field called a *honeypot*. Can a classifier learn from the remaining 3,860 submissions without amplifying errors in the original labels?

We compare eight classifiers. Each learns once from labeled data alone and again through self-training. We measure both versions on the same unseen messages.

## What the data looks like

| Submission group | Rows | Share | How the label is assigned |
|---|---:|---:|---|
| Bot | 1,573 | 27.3% | The hidden URL field contains a value |
| Human | 333 | 5.8% | The field is blank within the first 1,906 rows |
| Unlabeled | 3,860 | 66.9% | The field is blank after row 1,906 |

![All submissions compared with the labeled subset](docs/images/notebook-plot-2.png)

**Why accuracy alone can mislead.** Bots account for 82.5% of labeled submissions. A rule that labels every submission Bot would achieve about 82.5% accuracy on this subset while missing every Human. We use **Macro F1**, the average of the two class-specific F1 scores, to give both classes equal weight.

### Missing fields and repeated messages

![Share of submissions with a value in each field](docs/images/coverage.png)

The workbook has 214 exact duplicate rows. Of all submissions, 527 have no message, 2,712 have no email and 2,720 have no phone number. A zero length can therefore reflect an empty form field. Contact details are also less complete in the unlabeled portion, so a model may learn differences between forms or collection periods.

### What varies across submissions?

![Lengths, links, punctuation and email indicators](docs/images/notebook-plot-3.png)

Among nonempty messages, the median length is 120 characters and the longest is 32,767. The log scale keeps short messages visible. The final link and punctuation bins combine the long tails for display only.

![Cumulative distributions of message length, link count and word count by proxy class](docs/images/class-features.png)

Each curve shows the fraction of a class at or below a given value. A gap between curves indicates a difference in the distributions. Overlap explains why a single length cutoff cannot cleanly separate the classes. [Inspect feature correlations](docs/images/notebook-plot-1.png).

## Methodology

```mermaid
flowchart TD
    A["5,766 form submissions"] --> B["1,906 proxy labels"]
    A --> C["3,860 unlabeled"]
    B --> D["1,525 development rows"]
    B --> E["381 held-out rows"]
    C --> F["Exclude held-out message groups"]
    D --> G["Five grouped validation folds"]
    G --> H["Supervised baseline"]
    G --> I["Self-training"]
    F --> I
    I --> J["Accept confident predictions and refit"]
    J --> K["Select SSL winner by validation Macro F1"]
    K --> L["Compare all fitted models on the holdout"]
    H --> L
    E --> L
    L --> M["Explain the selected model with TreeSHAP"]
```

### 1. Create labels and protect the test set

Preserve the source order because the labeling rule depends on it. Normalize message case and whitespace, then assign identical messages to one group. All blank messages share a group. There are 35 groups with conflicting labels. Keeping them together prevents copies of the same message from appearing on both sides of a split.

Run the Python snippets in order from the **Code** directory.

```python
import ssl_models as s
import evaluation as ev

df = s.read_data()
y = s.labels(df)
groups = s.group_ids(df)

dev, test, folds = s.split_data(y, groups)
pool = s.pool_for(y, groups, dev)

print(len(dev), len(test), len(pool))  # 1525 381 3777
```

The first fold of a shuffled five-fold stratified group split reserves 381 labeled rows for testing. Removing 83 unlabeled copies of test messages leaves 3,777 candidates for the final refit. Inside cross-validation, each fold also excludes unlabeled copies of its validation messages.

### 2. Turn each submission into model inputs

Fit the vocabulary and scaling parameters on the labeled training portion of each fold. Apply those transformations to validation and eligible unlabeled rows. The honeypot, target, names, timestamps and raw contact strings stay out of the classifier.

| Input | Features |
|---|---|
| Message text | TF-IDF weights for words, word pairs or character sequences |
| Email | Length, digit indicator and provider pattern |
| Phone | Length of the phone string |
| Message structure | Character and word counts, occurrences of http, special characters, digit and uppercase fractions, URL indicator |

The search compares four text profiles. Two use up to 500 or 5,000 individual words, one uses up to 1,000 words and word pairs, and one uses up to 2,000 character sequences of length three or four. The selected character profile combines **2,000 text features and 11 numeric features** in a sparse matrix.

```python
train_idx, valid_idx = folds[0]
training_rows = dev[train_idx]

vectorizer, scaler, X = s.encode(
    df.Message.fillna(""),
    s.numeric_features(df),
    training_rows,
    "char2000",
)
```

### 3. Learn from unlabeled submissions

For each family, the supervised baseline stops after fitting labeled examples. The semi-supervised version repeats the following steps with its own predictions.

1. Fit the classifier on the current training set.
2. Score every remaining eligible submission.
3. Accept the most likely class only when its probability reaches the confidence threshold.
4. Add accepted examples to training, remove them from the pool and refit. Stop when nothing qualifies, the pool is empty or the iteration cap is reached.

The last fit includes the final accepted batch. Linear SVM uses grouped sigmoid calibration to produce probabilities. SGD uses logistic loss. The [training implementation](Code/ssl_models.py) keeps pseudo-labels separate across models and folds.

![Examples accepted per iteration, remaining pool, confidence and pseudo-label composition](docs/images/self-training.png)

The selected {winner} run added **{int(accepted.Bot.sum()):,} Bot and {int(accepted.Human.sum()):,} Human pseudo-labels**. It left {int(accepted.remaining.iloc[-1]):,} submissions unused. This imbalance makes independent review important. Confidence alone cannot establish whether a pseudo-label is correct.

### 4. Tune and compare the classifiers

Each of the eight families receives 30 randomized configurations in each training mode. Five grouped folds score each configuration. The top three SSL families receive a focused grid search over a classifier parameter and nearby confidence thresholds. This gives those families additional search budget.

| Search setting | Values |
|---|---|
| Initial confidence thresholds | 0.75, 0.80, 0.85, 0.90, 0.95, 0.99 |
| Self-training iteration caps | 5, 10, 20 |
| Selection metric | Mean validation Macro F1 |
| Random seed | 42 |
| Total configurations evaluated | {len(trials)} |

![Fold scores and validation performance at different confidence thresholds](docs/images/validation.png)

The boxes show variation across folds. The scatter plot includes trials with different classifier settings, so it cannot isolate the effect of the threshold alone. Discard SSL configurations that accept no unlabeled examples on development refit. See the [eligibility audit](Results/eligibility.csv) and [all search trials](Results/cross_validation_results.csv).

```python
results = s.experiment(df, workers=5)
leaders = ev.eligible_candidates(df, results)

fitted = {{}}
for name in s.SETTINGS:
    fitted[name] = ev.fit_pair(df, leaders, name)
    print(ev.training_summary(fitted[name]))
```

### 5. Lock the winner before evaluating the holdout

Select the highest mean validation Macro F1 among eligible SSL models. Break ties by lower prediction latency and then smaller compressed size. Save the winning pipeline before scoring the holdout. No pseudo-labels count as test labels.

```python
winner, comparison, curves = ev.evaluate(df, leaders, fitted)
print(winner)
print(comparison[["model", "mode", "macro_f1", "FP", "FN"]])
```

## Results

**{winner}** led the SSL models with validation Macro F1 of **{w.cv_f1:.4f}** and a fold standard deviation of {w.cv_sd:.4f}. Its holdout Macro F1 was **{w.macro_f1:.4f}**. Self-training improved {gains} of eight paired test scores. The strongest supervised test result came from {strongest} ({base.macro_f1.max():.4f}).

Follow a model name for its search space and class-specific results. The change column compares test Macro F1. FP counts Human submissions flagged as Bot. FN counts missed Bots.

| Model | SSL validation | Supervised test | SSL test | Change | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

![Paired test scores and holdout metrics](docs/images/comparison.png)

### What the winner gets wrong

![Confusion matrices with proxy labels on rows and predictions on columns](docs/images/confusion.png)

The winner caught **{int(w.TP)} of {int(w.TP+w.FN)} Bots** but flagged **{int(w.FP)} of {int(w.TN+w.FP)} Human submissions**. Its {w.accuracy:.2%} accuracy hides that cost. Use the scores to prioritize manual review until independently labeled data shows that the false-positive rate is acceptable.

The comparison reflects separately tuned procedures on one split. Changes in the vocabulary, classifier parameters and search budget can also affect the scores. Near-duplicates or messages from the same sender may remain across groups.

[Full metrics](Results/model_comparison.csv) · [Class reports](Results/classification_reports.json) · [Selected parameters](Results/best_parameters.json) · [ROC and precision–recall](docs/images/curves.png) · [Runtime and size](docs/images/cost.png) · [Learning curve and permutation importance](docs/images/diagnostics.png)

## Run the experiment

1. Use Python 3.14 and a Jupyter frontend. From the repository root run `python -m pip install -r requirements.txt`.
2. Place the private workbook in `Data/data.xlsx` or supply the equivalent original-order `Data/dataset.csv`.
3. Open [Code/model.ipynb](Code/model.ipynb) and run the cells in order. Section 08 contains one cell per classifier. Run all eight before evaluating the holdout. Matching search checkpoints are reused. Move the Results directory aside to force a full search.
4. Run `python Code/test_experiment.py` to check splits, labels and saved predictions. Run `python Code/verify_folds.py` to replay the 80 selected fold fits.

The saved pipeline at `Models/best_model.joblib` accepts Message, Email and Phone Number. Keep it private because the learned vocabulary may contain sensitive data. Load only trusted artifacts with the Code directory on the Python import path.

This experiment builds on Jahin, Tahmid and Zaman's *FormTrapAI: A Semi-Supervised Lightweight Framework for Detecting Form Submission Abuse on Low Resource Servers*.

## Explainable AI

### Which features move the prediction?

Section 14 uses XGBoost's built-in **TreeSHAP** to explain the selected model on the 381 held-out submissions. The baseline plus all feature contributions gives the Bot log-odds. Applying the sigmoid reconstructs the Bot score. The implementation checks both calculations for every row.

![Global SHAP importance and distribution of signed contributions](docs/images/shap-global.png)

Message text had the largest average contribution, followed by phone length and email length. The text bar groups 2,000 signed TF-IDF contributions before taking the absolute value. It measures their combined effect. Orange moves the score toward Bot and teal toward Human.

### How does a field value affect the decision?

![SHAP dependence on phone, email and message lengths](docs/images/shap-dependence.png)

The horizontal axis shows the original field value. The vertical axis shows how much it moved the score. Points at the same length can have different effects because the model considers other features too.

### Why was a Human submission flagged?

![SHAP waterfall examples for correct decisions, false alarms and missed bots](docs/images/shap-examples.png)

In the lower-left example, email length reduced Bot log-odds by about 0.77, but message text added 0.76. The remaining features lowered the score further without crossing the decision boundary. The model assigned a **90.6% Bot score** to a submission labeled Human. This illustrates why even confident predictions need review.

Each panel shows one example near its group's median score. SHAP explains the model's reasoning under the honeypot labeling rules. It cannot verify the sender's identity or establish causality.

[Detailed SHAP walkthrough](docs/explainable-ai.md) · [Feature contributions](Results/shap_importance.csv) · [Explanation code](Code/explain_model.py)
"""
    (ROOT/"README.md").write_text(readme, encoding="utf-8")

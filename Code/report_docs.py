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
    readme = f"""# FormTrapAI · Form submission abuse detection

Can a small labeled sample support a useful bot classifier when most submissions are unlabeled? This offline study compares eight self-training models with their supervised counterparts. The application is CPU-based screening of web forms.

**{winner}** won the SSL comparison by development Macro F1 ({w.cv_f1:.4f} ± {w.cv_sd:.4f} fold SD). Its held-out Macro F1 was **{w.macro_f1:.4f}**. It flagged {int(w.FP)} Human submissions and missed {int(w.FN)} Bots. Self-training improved {gains} of eight paired test scores. The strongest supervised test result was {strongest} ({base.macro_f1.max():.4f}).

**Review before blocking.** Only {int(w.TN)} of {int(w.TN+w.FP)} Human examples were recognized correctly. The selected pipeline added {int(accepted.Bot.sum()):,} Bot and {int(accepted.Human.sum()):,} Human pseudo-labels. This imbalance warrants manual review of the newly labeled pool. Use these predictions to prioritize review until false positives are reduced.

[Open the notebook](Code/model.ipynb) · [Full metrics](Results/model_comparison.csv) · [Selected parameters](Results/best_parameters.json) · [Per-class reports](Results/classification_reports.json)

## Results

Follow a model name for the algorithm, strengths, limitations, settings and error counts. All scores below are Macro F1. The change is SSL minus supervised on the same holdout. FP counts Human submissions flagged as Bot. FN counts missed Bots.

| Model | SSL validation | Supervised test | SSL test | Change | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

![Paired evaluation](docs/images/comparison.png)

## Data and split

The workbook contains 5,766 submissions. A nonblank honeypot gives the Bot proxy (1,573 rows). A blank honeypot in the first 1,906 rows gives the Human proxy (333). The remaining 3,860 rows are unlabeled. Preserve the source order.

Group exact messages after case and whitespace normalization, including one group for blank messages. The first fold of a shuffled five-fold stratified group split (seed 42) reserves 381 labeled examples. The remaining 1,525 support model selection. Excluding copies of test messages leaves 3,777 eligible unlabeled examples. Each inner fold also excludes copies of validation messages.

![Class composition](docs/images/notebook-plot-2.png)

## Training protocol

1. Fit TF-IDF and nonnegative maximum absolute scaling on labeled training rows in each fold. The word profiles use 500 or 5,000 unigrams or 1,000 uni/bigrams. Character features use up to 2,000 within-word 3–4 grams. Minimum document frequency is two.
2. Add email length, digit and provider flags, phone length, message length, http and special character counts, word count, digit and uppercase ratios and URL presence. Exclude the honeypot, label, names, timestamps and raw contact strings.
3. Tune 30 configurations per family and mode with five grouped folds. Each SSL model repeatedly accepts its own confident predictions. Search thresholds from 0.75 through 0.99 and caps of 5, 10 or 20. Refine the leading three SSL families by grid search. The extra search budget can favor SSL. [All {len(trials)} trials](Results/cross_validation_results.csv) include fold scores.
4. Discard SSL settings that admit zero examples on development refit ([eligibility audit](Results/eligibility.csv)). Select the SSL winner by mean validation Macro F1, breaking ties by latency then compressed size. Refit on development data, save the winner and evaluate every selected pipeline on the untouched labeled holdout. The saved model excludes the test set.

![Pseudo-label audit](docs/images/self-training.png)

[Field coverage](docs/images/coverage.png) · [Feature distributions](docs/images/notebook-plot-3.png) · [Class comparison](docs/images/class-features.png) · [Correlations](docs/images/notebook-plot-1.png) · [Validation](docs/images/validation.png) · [Confusion matrices](docs/images/confusion.png) · [ROC and PR](docs/images/curves.png) · [Costs](docs/images/cost.png) · [Learning and importance](docs/images/diagnostics.png)

## Reproduce

Use Python 3.14 and a Jupyter frontend. Place the private workbook in `Data/data.xlsx` or use the equivalent ordered `Data/dataset.csv`. From the project root run `python -m pip install -r requirements.txt`, then run all cells in [model.ipynb](Code/model.ipynb) with that environment. The notebook works from the root or Code directory.

- [ssl_models.py](Code/ssl_models.py) handles features, grouped splitting, self-training and tuning. [run_search.py](Code/run_search.py) runs the search alone. Five worker processes are used by default.
- [evaluation.py](Code/evaluation.py) fits and verifies the saved pipeline, exports aggregate metrics and computes diagnostics. [report_docs.py](Code/report_docs.py) regenerates this README and the eight model notes.
- Search checkpoints are reused for matching training code and data. To force a fresh search, move the existing Results directory aside before running. Timing varies by hardware.
- Run `python Code/test_experiment.py` to check the split, labels, results and saved model. Run `python Code/verify_folds.py` to independently replay the 80 selected fold fits with convergence warnings treated as errors.
- The local `Models/best_model.joblib` includes learned vocabulary. Keep it private and load only trusted files. The notebook demonstrates inference using a DataFrame with Message, Email and Phone Number. Keep Code on the Python import path when loading the pipeline.

## Interpretation and limitations

The labels are proxies. There are 35 groups with conflicting labels. Exact grouping cannot isolate every near-duplicate or sender. Later unlabeled rows have different field coverage, and confident predictions can reinforce errors. A high Bot average precision is easier to obtain when Bots dominate. Inspect Human recall before considering a blocking rule.

The learning curve reuses selected settings on development folds. Permutation importance shuffles the text block or one numeric signal at a time on the holdout. Both are descriptive diagnostics. Validate on a later, independently reviewed sample before deployment.

## Reference

Jahin, A., Tahmid, M. A., and Zaman, S. *FormTrapAI: A Semi-Supervised Lightweight Framework for Detecting Form Submission Abuse on Low Resource Servers.* [Local paper](Paper/). This repository extends the experiment with a grouped multi-model comparison.
"""
    (ROOT/'README.md').write_text(readme,encoding='utf-8')

# FormTrapAI · Form submission abuse detection

Can a small labeled sample support a useful bot classifier when most submissions are unlabeled? This offline study compares eight self-training models with their supervised counterparts. The application is CPU-based screening of web forms.

**XGBoost** won the SSL comparison by development Macro F1 (0.7632 ± 0.0363 fold SD). Its held-out Macro F1 was **0.7734**. It flagged 33 Human submissions and missed 9 Bots. Self-training improved 5 of eight paired test scores. The strongest supervised test result was Random Forest (0.7663).

**Review before blocking.** Only 33 of 66 Human examples were recognized correctly. The selected pipeline added 2,863 Bot and 8 Human pseudo-labels. This imbalance warrants manual review of the newly labeled pool. Use these predictions to prioritize review until false positives are reduced.

[Open the notebook](Code/model.ipynb) · [Full metrics](Results/model_comparison.csv) · [Selected parameters](Results/best_parameters.json) · [Per-class reports](Results/classification_reports.json)

## Results

Follow a model name for the algorithm, strengths, limitations, settings and error counts. All scores below are Macro F1. The change is SSL minus supervised on the same holdout. FP counts Human submissions flagged as Bot. FN counts missed Bots.

| Model | SSL validation | Supervised test | SSL test | Change | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| [XGBoost](docs/models/xgboost.md) | 0.7632 | 0.7623 | 0.7734 | +0.0111 | 33 | 9 |
| [Random Forest](docs/models/random_forest.md) | 0.7582 | 0.7663 | 0.7383 | -0.0279 | 35 | 15 |
| [LightGBM](docs/models/lightgbm.md) | 0.7562 | 0.7510 | 0.7583 | +0.0073 | 37 | 5 |
| [Logistic Regression](docs/models/logistic_regression.md) | 0.7469 | 0.7383 | 0.7416 | +0.0033 | 35 | 14 |
| [Extra Trees](docs/models/extra_trees.md) | 0.7453 | 0.7524 | 0.7247 | -0.0278 | 36 | 17 |
| [SGD](docs/models/sgd.md) | 0.7446 | 0.7350 | 0.7515 | +0.0164 | 36 | 9 |
| [Complement NB](docs/models/complement_nb.md) | 0.7430 | 0.6324 | 0.7081 | +0.0758 | 34 | 27 |
| [Linear SVM](docs/models/linear_svm.md) | 0.7425 | 0.7318 | 0.7025 | -0.0293 | 39 | 17 |

![Paired evaluation](docs/images/comparison.png)

## Data and split

The workbook contains 5,766 submissions. A nonblank honeypot gives the Bot proxy (1,573 rows). A blank honeypot in the first 1,906 rows gives the Human proxy (333). The remaining 3,860 rows are unlabeled. Preserve the source order.

Group exact messages after case and whitespace normalization, including one group for blank messages. The first fold of a shuffled five-fold stratified group split (seed 42) reserves 381 labeled examples. The remaining 1,525 support model selection. Excluding copies of test messages leaves 3,777 eligible unlabeled examples. Each inner fold also excludes copies of validation messages.

![Class composition](docs/images/notebook-plot-2.png)

## Training protocol

1. Fit TF-IDF and nonnegative maximum absolute scaling on labeled training rows in each fold. The word profiles use 500 or 5,000 unigrams or 1,000 uni/bigrams. Character features use up to 2,000 within-word 3–4 grams. Minimum document frequency is two.
2. Add email length, digit and provider flags, phone length, message length, http and special character counts, word count, digit and uppercase ratios and URL presence. Exclude the honeypot, label, names, timestamps and raw contact strings.
3. Tune 30 configurations per family and mode with five grouped folds. Each SSL model repeatedly accepts its own confident predictions. Search thresholds from 0.75 through 0.99 and caps of 5, 10 or 20. Refine the leading three SSL families by grid search. The extra search budget can favor SSL. [All 498 trials](Results/cross_validation_results.csv) include fold scores.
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

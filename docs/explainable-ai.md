# Explainable AI (XAI) with TreeSHAP

[Notebook, section 14](../Code/model.ipynb) · [XGBoost training notes](models/xgboost.md) · [SHAP implementation](../Code/explain_model.py) · [Feature scores](../Results/shap_importance.csv)

**What led the model to flag a form submission?** The selected self-training XGBoost classifier relied most on the combined message text features, followed by phone length and email length. In the held-out data, it identified 306 of 315 submissions labeled Bot but also flagged 33 of 66 labeled Human. The examples below show why both outcomes deserve attention.

## Where explainability enters the workflow

Explainable AI (XAI) helps readers understand how a trained model reaches a prediction. This project uses SHAP (SHapley Additive exPlanations) after training and model selection. Each feature receives a signed contribution to a particular prediction. Aggregating those contributions across submissions gives a broader picture of model behavior.

The explanations cover the saved XGBoost pipeline and the same **381 labeled holdout submissions** used for evaluation. They describe the final classifier. They do not explain which unlabeled examples were selected during self-training or verify their pseudo-labels.

### From a form submission to a score

| Stage | What happens |
|---|---|
| Raw input | The pipeline reads the message, email and phone fields. The honeypot supplies a proxy label and stays out of the prediction features. |
| Text representation | The fitted TF-IDF vectorizer converts character sequences of length three and four into 2,000 weighted features. |
| Numeric representation | Eleven scaled features describe lengths, counts, character ratios and flags. |
| Prediction | XGBoost receives the same sparse matrix of 2,011 features used for inference. |
| Explanation | XGBoost's built-in TreeSHAP returns 2,011 contributions and one baseline per row. |
| Display | The charts combine the signed text contributions into one group and show the eleven numeric features separately. Raw text and contact details are omitted. |

## How to read a SHAP value

The baseline is the model's reference score in **log-odds**. A positive contribution moves the prediction toward Bot. A negative contribution moves it toward Human. A contribution of +0.5 does not mean a 50 percentage point increase in probability.

```text
Bot log-odds = baseline + sum of all SHAP contributions
Bot score   = 1 / (1 + exp(-Bot log-odds))
```

Zero log-odds corresponds to a Bot score of 50%. The baseline in this run was about +3.05, so several negative contributions may be needed to move a submission below the decision boundary. The baseline is a property of the fitted model, not the observed Bot percentage in the test set.

## 1. Which features matter most?

![Mean absolute contributions and signed contributions across 381 submissions](images/shap-global.png)

The left panel ranks features by the average magnitude of their contributions. In the right panel, one dot represents one submission for that feature. Teal points to the left favor Human and orange points to the right favor Bot.

| Feature or group | Mean absolute SHAP | Mean signed SHAP |
|---|---:|---:|
| Message TF-IDF | 0.952 | +0.532 |
| Phone length | 0.695 | −0.486 |
| Email length | 0.476 | −0.359 |
| Message length | 0.293 | +0.024 |
| Special characters | 0.054 | +0.004 |
| Email provider flag | 0.047 | +0.001 |
| Word count | 0.037 | +0.001 |
| Uppercase fraction | 0.005 | +0.000 |
| Digit fraction | 0.002 | −0.000 |
| Digit in email, link count and URL presence | 0 each | 0 each |

**Why show both columns?** Message length had an average impact of 0.293 but a signed mean of only +0.024. Its effects in opposite directions largely canceled. The same cancellation can occur within the text group because all 2,000 text contributions are added for each row before taking the absolute value. The group ranking does not identify a single decisive word.

Values are rounded to three decimals. The [full CSV](../Results/shap_importance.csv) retains the small signed values and the zero-impact features omitted from the plot.

## 2. How do input values relate to predictions?

![Phone, email and message lengths plotted against their contributions](images/shap-dependence.png)

Read each panel from left to right. The horizontal axis shows the original field length in characters. The vertical axis shows its contribution to Bot log-odds. The message-length axis uses logarithmic spacing above 10 characters to accommodate long messages.

Start with points at the same horizontal position. Their vertical spread shows how the model can assign different contributions to the same length in different submissions. A zero length may represent a missing field. Form design and data collection can therefore influence these patterns.

## 3. Why did a particular submission get flagged?

![Four waterfall charts explaining correct decisions, false positives and false negatives](images/shap-examples.png)

Each panel shows one submission closest to the median Bot score within its outcome group. The count in the title covers the entire group. The displayed score belongs only to the example.

| Outcome | Holdout count | Example Bot score |
|---|---:|---:|
| Bot detected | 306 | 96.9% |
| Human accepted | 33 | 22.9% |
| Human flagged as Bot | 33 | 90.6% |
| Bot missed | 9 | 37.9% |

**Walkthrough of the false positive.** Starting at +3.05, email length reduced the score by about 0.77 log-odds. Message text added 0.76, nearly canceling that reduction. Phone length, special characters and the remaining features lowered it by another 0.77 combined. The final margin was about +2.27, equivalent to a 90.6% Bot score. The submission still carried a Human proxy label.

For comparison, the correctly accepted Human example had negative contributions from email length, message length, message text and phone length. Together they moved the margin below zero. These examples illustrate different model decisions without exposing individual submissions.

## Verification and limitations

- The implementation uses XGBoost's exact TreeSHAP calculation with `pred_contribs=True` and `approx_contribs=False`. No separate SHAP package is required.
- For all 381 rows, the reconstructed margins matched XGBoost's raw outputs and the converted scores matched the pipeline's Bot probabilities within numerical tolerance.
- SHAP measures how the fitted model uses observed features. It cannot establish that changing a phone number or shortening a message causes a sender to be a bot.
- The labels come from honeypot rules. Confidence can be high even for an incorrect prediction. Given the 50% false-positive rate among Human proxy labels, prioritize manual review before enabling automatic blocking.

## Reproduce the figures

With the original ordered dataset and the trusted local `Models/best_model.joblib` available, run Setup and section 14 of the [notebook](../Code/model.ipynb). The section expects an XGBoost winner. It loads the saved pipeline, reconstructs the grouped holdout, checks the scores and regenerates the three charts and CSV without retraining.

The numbers in this guide describe the current run. If the data, split or model changes, rerun the section and update the tables and example interpretation.

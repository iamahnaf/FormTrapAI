"""TreeSHAP explanations for the saved binary XGBoost pipeline."""
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from scipy.special import expit

import ssl_models as s

BOT, HUMAN, INK = "#C65032", "#11796F", "#243952"
NAMES = [
    "Email length", "Digit in email", "Email provider flag", "Phone length",
    "Message length", "Link count", "Special characters", "Word count",
    "Digit fraction", "Uppercase fraction", "URL present",
]


def explain_holdout():
    """Compute exact contributions on the same sparse inputs used for prediction."""
    pipeline = joblib.load(s.ROOT / "Models/best_model.joblib")
    if not isinstance(pipeline[-1], xgb.XGBClassifier):
        raise TypeError("This section needs a saved XGBoost winner.")

    data = s.read_data()
    labels = s.labels(data)
    _, test, _ = s.split_data(labels, s.group_ids(data))
    rows = data.iloc[test]
    raw = s.numeric_features(rows).reset_index(drop=True)
    raw.columns = NAMES

    matrix = pipeline[0].transform(rows)
    booster = pipeline[-1].get_booster()
    inputs = xgb.DMatrix(matrix)
    values = booster.predict(inputs, pred_contribs=True, approx_contribs=False)
    baseline = values[:, -1]
    n_text = matrix.shape[1] - raw.shape[1]

    # Aggregate signed text effects before taking absolute values.
    effects = pd.DataFrame(values[:, n_text:-1], columns=NAMES)
    effects.insert(0, "Message TF-IDF", values[:, :n_text].sum(axis=1))
    margin = baseline + effects.sum(axis=1).to_numpy()
    scores = pipeline.predict_proba(rows)[:, 1]
    np.testing.assert_allclose(margin, booster.predict(inputs, output_margin=True), atol=1e-5)
    np.testing.assert_allclose(expit(margin), scores, atol=1e-6)

    cases = pd.DataFrame(dict(proxy=labels[test], prediction=pipeline.predict(rows),
                              bot_score=scores, baseline=baseline))
    return raw, effects, cases, n_text


def global_view(effects):
    importance = effects.abs().mean().sort_values(ascending=False)
    summary = importance.rename("mean_abs_shap").to_frame()
    summary["mean_signed_shap"] = effects.mean()
    summary.to_csv(s.OUT / "shap_importance.csv", index_label="feature")

    names = importance[importance > 0].index
    y = np.arange(len(names))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5.3), sharey=True, layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.45]},
    )
    bars = left.barh(y, importance[names], color="#345C85", height=.58)
    left.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    left.set(yticks=y, yticklabels=names, xlabel="Mean absolute SHAP (log-odds)",
             xlim=(0, importance.max()*1.24), title="Average impact")
    left.invert_yaxis()

    rng = np.random.default_rng(42)
    for i, name in enumerate(names):
        v = effects[name].to_numpy()
        right.scatter(v, i + rng.uniform(-.25, .25, len(v)), s=9,
                      c=np.where(v > 0, BOT, HUMAN), alpha=.36, linewidths=0)
    right.axvline(0, color=INK, lw=1)
    right.set(title="One dot per submission",
              xlabel="Toward Human    ←    SHAP (log-odds)    →    Toward Bot")
    fig.suptitle(f"TreeSHAP across {len(effects)} held-out submissions", weight="bold")
    return summary


def dependence(raw, effects):
    names = effects[raw.columns].abs().mean().nlargest(3).index
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, name in zip(axes, names):
        v = effects[name]
        ax.axhline(0, color=INK, lw=1)
        ax.scatter(raw[name], v, c=np.where(v > 0, BOT, HUMAN), alpha=.48, s=19)
        ax.set_xlabel(name)
        if raw[name].max() > 500:
            ax.set_xscale("symlog", linthresh=10)
            ax.set_xlabel(name + " (log above 10)")
    axes[0].set_ylabel("SHAP contribution to Bot log-odds")
    fig.suptitle("How observed feature values relate to the prediction", weight="bold")


def examples(effects, cases):
    """Choose the observation closest to the median Bot score in each group."""
    panels = []
    for truth, pred, title in [(1, 1, "Bot detected"), (0, 0, "Human accepted"),
                               (0, 1, "Human flagged as Bot"), (1, 0, "Bot missed")]:
        scores = cases.loc[(cases.proxy == truth) & (cases.prediction == pred), "bot_score"]
        if not scores.empty:
            panels.append((title, (scores - scores.median()).abs().idxmin(), len(scores)))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, (title, idx, count) in zip(axes.flat, panels):
        ax.set_visible(True)
        row = cases.loc[idx]
        parts = effects.loc[idx]
        top = parts.abs().nlargest(4).index
        shifts = parts[top].copy()
        shifts["Other features"] = parts.drop(top).sum()
        start = float(row.baseline)
        ax.axvline(0, color=INK, lw=1, ls="--")
        for i, delta in enumerate(shifts):
            end = start + delta
            ax.barh(i, delta, left=start, height=.55, color=BOT if delta > 0 else HUMAN)
            ax.plot([end, end], [i+.27, i+.73], color="#8192A4", lw=1)
            start = end
        ax.scatter([row.baseline, start], [-1, 5], color=INK, zorder=3)
        labels = [f"Base  {row.baseline:+.2f}"]
        labels += [f"{name}  {v:+.2f}" for name, v in shifts.items()]
        labels += [f"Final  {start:+.2f}"]
        ax.set_yticks(range(-1, 6), labels, fontsize=9)
        ax.use_sticky_edges = False
        ax.margins(x=.08)
        ax.invert_yaxis()
        ax.set_title(f"{title}  ·  {count} cases", loc="left", weight="bold", fontsize=11)
        ax.set_xlabel(f"Bot log-odds   |   Example Bot score {row.bot_score:.1%}")
    fig.suptitle("From the model baseline to one prediction per outcome", weight="bold")

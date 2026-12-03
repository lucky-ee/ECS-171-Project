from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score, roc_curve,
                             average_precision_score, precision_recall_curve)

from src.config import experiment_seeds
from src.data import prepare_dataset

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "final_eval"


MODEL_SEED = experiment_seeds[0]

MODELS = [
    ("xgboost", "XGBoost", "#2a78d6"),
    ("random_forest", "Random forest", "#eb6834"),
    ("neural_network", "Neural network", "#1baf7a"),
    ("logistic_regression", "Logistic regression", "#eda100"),
]

DATASETS = [("adult", "Adult"), ("ai4i", "AI4I")]

BAR_METRICS = [
    ("accuracy", "Accuracy"),
    ("f1", "F1"),
    ("macro_f1", "Macro F1"),
    ("precision", "Precision"),
    ("recall", "Recall\n(sensitivity)"),
    ("specificity", "Specificity"),
    ("mcc", "MCC"),
    ("average_precision", "Average\nprecision"),
    ("roc_auc", "ROC-AUC"),
]



def test_split(dataset):
    data = prepare_dataset(dataset)
    return data["X_test"], data["y_test"]



def scores_and_threshold(saved, X):
    model = saved["model"]
    threshold = saved["threshold"]
    preprocessor = saved["preprocessor"]

    X_preprocessed = preprocessor.transform(X)
    scores = model.predict_proba(X_preprocessed)[:, 1]

    return scores, float(threshold)



def evaluate():
    rows, roc_curves, pr_curves, matrices = [], {}, {}, {}

    for ds, _ in DATASETS:
        X_test, y_test = test_split(ds)

        for key, name, _ in MODELS:
            path = ROOT / "models" / key / f"{ds}_clean.joblib"

            if not path.exists():
                print(f"Skipping {name} on {ds}: {path.relative_to(ROOT)} not found")
                continue

            saved = joblib.load(path)
            score, threshold = scores_and_threshold(saved, X_test)

            pred = (score >= threshold).astype(int)

            tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

            rows.append({
                "dataset": ds,
                "model": key,
                "seed": MODEL_SEED,
                "threshold": threshold,
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred, zero_division=0),
                "specificity": tn / (tn + fp) if tn + fp else 0.0,
                "f1": f1_score(y_test, pred, zero_division=0),
                "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
                "mcc": matthews_corrcoef(y_test, pred),
                "average_precision": average_precision_score(y_test, score),
                "roc_auc": roc_auc_score(y_test, score),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            })

            
            roc_curves[(ds, key)] = roc_curve(y_test, score)
            pr_curves[(ds, key)] = precision_recall_curve(y_test, score)

            
            matrices[(ds, key)] = np.array([[tp, fp], [fn, tn]])

    return pd.DataFrame(rows), roc_curves, pr_curves, matrices



def plot_bars(metrics, show=False):
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(20, 5.5), sharey=True)

    x = np.arange(len(BAR_METRICS))
    present = [m for m in MODELS if m[0] in set(metrics.model)]
    width = 0.8 / len(present)


    min_score = min(0.0, metrics["mcc"].min())

    for ax, (ds, ds_name) in zip(axes, DATASETS):
        for i, (key, name, color) in enumerate(present):
            row = metrics[(metrics.dataset == ds) & (metrics.model == key)]

            if row.empty:
                continue

            values = [row.iloc[0][m] for m, _ in BAR_METRICS]
            pos = x - 0.4 + width * (i + 0.5)

            ax.bar(pos, values, width * 0.92, color=color, label=name)

            for p, v in zip(pos, values):
                ax.text(p, v + 0.012 if v >= 0 else v - 0.012,
                        f"{v:.2f}", ha="center",
                        va="bottom" if v >= 0 else "top",
                        fontsize=8, color="#333333")

        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in BAR_METRICS])
        ax.set_ylim(min_score - 0.08 if min_score < 0 else 0, 1.10)
        ax.set_title(ds_name, fontsize=13, loc="left")
        ax.grid(axis="y", color="#e4e4e0", lw=1)
        ax.set_axisbelow(True)

        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Test score")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(handles, labels, loc="upper center",
               ncol=len(labels), frameon=False, fontsize=11)

    fig.text(0.5, 0.005, f"Saved clean models (seed {MODEL_SEED}), evaluated on the untouched test set. "
             "Classification thresholds selected using validation F1.",
             ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(OUT / "metrics_bars.png", dpi=200)

    plt.show() if show else plt.close(fig)


def plot_roc(metrics, curves, show=False):
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(13, 5.8))

    for ax, (ds, ds_name) in zip(axes, DATASETS):
        for key, name, color in MODELS:
            if (ds, key) not in curves:
                continue

            fpr, tpr, _ = curves[(ds, key)]

            auc = metrics[
                (metrics.dataset == ds) & (metrics.model == key)
            ].iloc[0]["roc_auc"]

            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f"{name} (AUC = {auc:.3f})")

        ax.plot([0, 1], [0, 1], ls="--", color="#555555",
                lw=1.2, label="Random guess (AUC = 0.5)")

        ax.set(xlim=(0, 1), ylim=(0, 1.01),
               title=ds_name,
               xlabel="False positive rate (1 - specificity)",
               ylabel="True positive rate (sensitivity)")

        ax.title.set_ha("left")
        ax.title.set_x(0)
        ax.grid(color="#e4e4e0", lw=1)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="lower right", fontsize=10)

        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    fig.text(0.5, 0.005, f"Saved clean models (seed {MODEL_SEED}).",
             ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "roc_curves.png", dpi=200)

    plt.show() if show else plt.close(fig)



def plot_pr(metrics, curves, show=False):
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(13, 5.8))

    for ax, (ds, ds_name) in zip(axes, DATASETS):
        for key, name, color in MODELS:
            if (ds, key) not in curves:
                continue

            precision, recall, _ = curves[(ds, key)]

            ap = metrics[
                (metrics.dataset == ds) & (metrics.model == key)
            ].iloc[0]["average_precision"]

            ax.step(recall, precision, where="post", color=color,
                    lw=2, label=f"{name} (AP = {ap:.3f})")

        
        ds_metrics = metrics[metrics.dataset == ds]

        if not ds_metrics.empty:
            row = ds_metrics.iloc[0]
            positive_rate = (row["tp"] + row["fn"]) / (
                row["tp"] + row["fp"] + row["fn"] + row["tn"]
            )

            ax.axhline(positive_rate, ls="--", color="#555555", lw=1.2,
                       label=f"Random ranking ({positive_rate:.3f})")

        ax.set(xlim=(0, 1), ylim=(0, 1.01),
               title=ds_name, xlabel="Recall", ylabel="Precision")

        ax.title.set_ha("left")
        ax.title.set_x(0)
        ax.grid(color="#e4e4e0", lw=1)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="lower left", fontsize=10)

        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    fig.text(0.5, 0.005, f"Saved clean models (seed {MODEL_SEED}).",
             ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "precision_recall_curves.png", dpi=200)

    plt.show() if show else plt.close(fig)



def plot_confusion(matrices, show=False):
    present = [m for m in MODELS
               if any((ds, m[0]) in matrices for ds, _ in DATASETS)]

    fig, axes = plt.subplots(len(DATASETS), len(present),
                             figsize=(3.6 * len(present), 7.2),
                             squeeze=False)

    positive = {"adult": "> $50K", "ai4i": "Failure"}

    for r, (ds, ds_name) in enumerate(DATASETS):
        for c, (key, name, _) in enumerate(present):
            ax = axes[r, c]

            if (ds, key) not in matrices:
                ax.axis("off")
                continue

            m = matrices[(ds, key)]

            totals = m.sum(axis=0, keepdims=True)
            normalized = np.divide(m, totals, out=np.zeros_like(m, dtype=float),
                                   where=totals != 0)

            ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)

            for i in range(2):
                for j in range(2):
                    share = normalized[i, j]

                    ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center",
                            fontsize=12, color="white" if share > 0.6 else "#14213D")

            ticks = [positive[ds], "Other"]

            ax.set_xticks([0, 1], [f"Actual\n{t}" for t in ticks], fontsize=9)
            ax.set_yticks([0, 1], [f"Predicted\n{t}" for t in ticks], fontsize=9)
            ax.set_title(f"{ds_name}: {name}", fontsize=11, loc="left")

    fig.text(0.5, 0.005, f"Saved clean models (seed {MODEL_SEED}). "
             "Rows = predicted, columns = actual. TP top left, TN bottom right. "
             "Shading represents the share of each actual class.",
             ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "confusion_matrices.png", dpi=200)

    plt.show() if show else plt.close(fig)


def main(show=False):
    OUT.mkdir(parents=True, exist_ok=True)

    metrics, roc_curves, pr_curves, matrices = evaluate()

    if metrics.empty:
        print("No saved models found under models/. Run the model notebooks first.")
        return metrics

    metrics.to_csv(OUT / "metrics.csv", index=False)

    plot_bars(metrics, show)
    plot_roc(metrics, roc_curves, show)
    plot_pr(metrics, pr_curves, show)
    plot_confusion(matrices, show)

    cols = ["dataset", "model", "seed", "accuracy", "precision",
            "recall", "specificity", "f1", "macro_f1", "mcc",
            "average_precision", "roc_auc"]

    print(metrics[cols].round(4).to_string(index=False))
    print(f"\nSaved final evaluation results and figures to {OUT}")

    return metrics


if __name__ == "__main__":
    main(show=True)
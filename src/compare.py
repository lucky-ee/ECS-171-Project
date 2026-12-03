from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
METRICS = ["accuracy", "precision", "recall", "f1", "average_precision"]


def load_all():
    frames = []

    for path in sorted(RESULTS.glob("*/*/test.csv")):
        model, condition = path.parent.parent.name, path.parent.name

        df = pd.read_csv(path)
        df["model"] = model
        df["corruption_type"] = condition

        if "missing_rate" not in df:
            df["missing_rate"] = 0.0

        frames.append(df)

    if not frames:
        raise FileNotFoundError("No test results found under results/.")

    keep = ["model", "dataset", "corruption_type", "missing_rate",
            "seed", *METRICS]

    runs = pd.concat(frames, ignore_index=True)[keep]

    keys = ["model", "dataset", "corruption_type", "missing_rate", "seed"]

    if runs.duplicated(subset=keys).any():
        raise ValueError("Duplicate experimental runs found in saved results.")

    return runs


STYLES = {
    "xgboost":             dict(label="XGBoost", color="#2a78d6", marker="o", ls="-"),
    "xgboost_imputed":     dict(label="XGBoost (blanks filled in)", color="#2a78d6", marker="o", ls="--"),
    "random_forest":       dict(label="Random forest", color="#eb6834", marker="s", ls="-"),
    "neural_network":      dict(label="Neural network", color="#1baf7a", marker="^", ls="-"),
    "logistic_regression": dict(label="Logistic regression", color="#eda100", marker="D", ls="-"),
}

MODELS = ["xgboost", "random_forest", "neural_network", "logistic_regression"]

DATASETS = [("adult", "Adult"), ("ai4i", "AI4I")]

PANELS = [("mcar", "Random missing values"),
          ("mnar", "Value-dependent missing"),
          ("noise", "Measurement noise"),
          ("label_flip", "Label flips")]

INFERENCE_PANELS = [("mcar_test", "Missing values during inference")]



def plot(runs, out=RESULTS / "comparison_ap.png", panels=PANELS):
    stats = runs.groupby(
        ["model", "dataset", "corruption_type", "missing_rate"]
    )["average_precision"].agg(["mean", "std"]).reset_index()

    fig, axes = plt.subplots(len(DATASETS), len(panels),
                             figsize=(max(8, 4.75 * len(panels)), 8.5),
                             sharey="row", squeeze=False)

    for r, (ds, ds_name) in enumerate(DATASETS):
        for c, (kind, title) in enumerate(panels):
            ax = axes[r, c]

            lines = [(m, m, kind) for m in MODELS]

            
            if kind in ("mcar", "mnar", "mcar_test"):
                imputed_condition = {
                    "mcar": "mcar_imputed",
                    "mnar": "mnar_imputed",
                    "mcar_test": "mcar_imputed_test",
                }[kind]

                lines.insert(1, ("xgboost_imputed", "xgboost", imputed_condition))

            for style_key, model, condition in lines:
                curve = stats[
                    (stats.model == model) &
                    (stats.dataset == ds) &
                    (stats.corruption_type == condition)
                ].sort_values("missing_rate")

                baseline_condition = "clean_imputed" if style_key == "xgboost_imputed" else "clean"

                baseline = stats[
                    (stats.model == model) &
                    (stats.dataset == ds) &
                    (stats.corruption_type == baseline_condition) &
                    (stats.missing_rate == 0)
                ]

                if curve.empty:
                    continue

                if baseline.empty:
                    raise ValueError(f"Missing {baseline_condition} baseline for {model} on {ds}")

                curve = pd.concat([baseline, curve], ignore_index=True)

                x = 100 * curve["missing_rate"].to_numpy()
                y = curve["mean"].to_numpy()
                std = curve["std"].to_numpy()

                s = STYLES[style_key]

                ax.plot(x, y, color=s["color"], marker=s["marker"],
                        ls=s["ls"], lw=2, ms=8, label=s["label"],
                        markeredgecolor="white", markeredgewidth=1.5)

                
                ax.fill_between(x, np.clip(y - std, 0, 1),
                                np.clip(y + std, 0, 1),
                                color=s["color"], alpha=0.12)

            ax.set_title(f"{ds_name}: {title}", fontsize=12, loc="left")
            ax.grid(axis="y", color="#e4e4e0", lw=1)
            ax.set_xticks([0, 10, 20, 30, 40])
            ax.set_xticklabels(["0%", "10%", "20%", "30%", "40%"])
            ax.set_ylim(0, 1.02)
            ax.set_axisbelow(True)

            for side in ["top", "right"]:
                ax.spines[side].set_visible(False)

            if c == 0:
                ax.set_ylabel("Test average precision")

            if r == len(DATASETS) - 1:
                ax.set_xlabel("Corruption rate")

    
    handles = {}

    for ax in axes.flat:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)

    fig.legend(handles.values(), handles.keys(),
               loc="upper center", ncol=min(5, len(handles)),
               frameon=False, fontsize=11)

    if panels == INFERENCE_PANELS:
        note = "Training, validation and test features contain random missing values."
    else:
        note = "Training and validation data are corrupted; test data remain unchanged."

    fig.text(0.5, 0.005, note + " Curves show mean ± 1 standard deviation across seeds.",
             ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out, dpi=200)

    print(f"Saved {out}")
    return fig



METRIC_NAMES = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "average_precision": "Average\nprecision",
}


POSITIVE_RATE = {"adult": 2338 / 9769, "ai4i": 68 / 2000}


def plot_metrics(runs, corruption_type="clean", missing_rate=0.0,
                 out=RESULTS / "metrics_by_model.png"):
    sel = runs[
        (runs.corruption_type == corruption_type) &
        (runs.missing_rate == missing_rate)
    ]

    if sel.empty:
        raise ValueError(f"No results for {corruption_type} at rate {missing_rate}")

    stats = sel.groupby(["dataset", "model"])[METRICS].agg(["mean", "std"])
    models = [m for m in MODELS if m in sel.model.unique()]

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(16, 5.5), sharey=True)
    x = np.arange(len(METRICS))
    width = 0.8 / len(models)

    for ax, (ds, ds_name) in zip(axes, DATASETS):
        for i, model in enumerate(models):
            if (ds, model) not in stats.index:
                continue

            row = stats.loc[(ds, model)]

            means = [row[(m, "mean")] for m in METRICS]
            stds = [row[(m, "std")] for m in METRICS]

            pos = x - 0.4 + width * (i + 0.5)
            s = STYLES[model]

            ax.bar(pos, means, width * 0.92, yerr=stds,
                   color=s["color"], label=s["label"],
                   error_kw=dict(ecolor="#555555", lw=1, capsize=2))

            for p, v, sd in zip(pos, means, stds):
                ax.text(p, v + (0 if np.isnan(sd) else sd) + 0.012, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=8, color="#333333")

        
        rate = POSITIVE_RATE[ds]

        for metric, value in [("accuracy", 1 - rate), ("average_precision", rate)]:
            j = METRICS.index(metric)

            ax.hlines(value, j - 0.45, j + 0.45, colors="#333333",
                      linestyles="--", lw=1.4,
                      label="Reference baseline" if metric == "accuracy" else None)

        ax.set_xticks(x)
        ax.set_xticklabels([METRIC_NAMES[m] for m in METRICS])
        ax.set_ylim(0, 1.12)
        ax.set_title(ds_name, fontsize=13, loc="left")
        ax.grid(axis="y", color="#e4e4e0", lw=1)
        ax.set_axisbelow(True)

        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)

    axes[0].set_ylabel("Test score (mean ± 1 std)")

    condition = "clean data" if corruption_type == "clean" else f"{missing_rate:.0%} {corruption_type}"
    test_description = "corrupted test set" if corruption_type.endswith("_test") else "untouched test set"

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               frameon=False, fontsize=11)

    fig.text(0.5, 0.005, f"Models trained on {condition}; evaluated on the {test_description}. "
             "Classification thresholds selected using validation F1.",
             ha="center", fontsize=9, color="#555555")

    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(out, dpi=200)

    print(f"Saved {out}")
    return fig


if __name__ == "__main__":
    runs = load_all()
    runs.to_csv(RESULTS / "all_test_results.csv", index=False)

    ap = runs.groupby(
        ["dataset", "corruption_type", "missing_rate", "model"]
    )["average_precision"].agg(["mean", "std"]).unstack("model").round(4)

    ap.to_csv(RESULTS / "comparison_ap.csv")

    plot(runs)

    plot(runs, out=RESULTS / "comparison_inference_ap.png",
         panels=INFERENCE_PANELS)

    plot_metrics(runs)

    pd.set_option("display.width", 200)
    print(ap.to_string())

    plt.show()
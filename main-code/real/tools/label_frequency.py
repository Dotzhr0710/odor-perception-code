"""Training-label frequency analyses for CaReOR, GCN and MPNN-POM."""
import argparse
from pathlib import Path

import numpy as np

from real.tools import runtime as c
from real.tools.prediction_analysis import (ROOT, PREDICTIONS, SEEDS, METRICS, eligible_labels,
    input_provenance, load_context, load_predictions, parse_seeds, per_label_areas,
    seed_stats, settings, write_csv)


def analyze(context, predictions, seeds, gcn_metrics=None):
    counts = (context["all_truth"][context["train_indices"]] == 1).sum(0)
    spec = settings()["label_frequency"]
    groups = np.where(counts <= spec["low_max"], "Low", np.where(counts <= spec["medium_max"], "Medium", "High"))
    eligible = eligible_labels(context["truth"])
    metrics = {model: np.stack([per_label_areas(values[seed], context["truth"])[0] for seed in seeds])
               for model, values in predictions.items()}
    if gcn_metrics is not None:
        c.require(gcn_metrics.shape == (len(seeds), len(counts), 2)
                  and np.isfinite(gcn_metrics[:, eligible]).all(), "Invalid archived GCN per-label metrics")
        metrics["gcn"] = gcn_metrics
    summaries, by_seed, per_label = [], [], []
    for model, values in metrics.items():
        for name in ("Low", "Medium", "High", "All"):
            use = eligible if name == "All" else eligible & (groups == name)
            means = values[:, use].mean(1)
            row = {"model": model, "group": name, "labels": int(use.sum())}
            for j, metric in enumerate(METRICS):
                row[metric] = seed_stats(means[:, j])
            summaries.append(row)
            for i, seed in enumerate(seeds):
                by_seed.append({"model": model, "group": name, "seed": seed, "labels": int(use.sum()),
                                **{metric: float(means[i, j]) for j, metric in enumerate(METRICS)}})
        for i, seed in enumerate(seeds):
            for j, task in enumerate(context["task_names"]):
                per_label.append({"model": model, "seed": seed, "label": task, "training_positives": int(counts[j]),
                                  "group": str(groups[j]), "evaluable": bool(eligible[j]),
                                  **{metric: float(values[i, j, k]) if eligible[j] else None
                                     for k, metric in enumerate(METRICS)}})
    return {"seeds": list(seeds), "split": "random", "evaluable_labels": int(eligible.sum()),
            "group_counts": {name: int((eligible & (groups == name)).sum()) for name in ("Low", "Medium", "High")},
            "groups": summaries}, by_seed, per_label


def plot_report(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lookup = {(row["model"], row["group"]): row for row in report["groups"]}
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for row, baseline in enumerate(("gcn", "mpnn_pom")):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            for offset, model in ((-.1, "careor"), (.1, baseline)):
                values = [lookup[model, group][metric] for group in ("Low", "Medium", "High")]
                ax.errorbar(np.arange(3) + offset, [v["mean"] for v in values],
                            yerr=[v["std"] for v in values], marker="o", capsize=3, label=model)
            ax.set(xticks=[0, 1, 2], xticklabels=["Low", "Medium", "High"], ylabel=metric)
            ax.legend()
    fig.tight_layout()
    fig.savefig(output / "label_frequency.svg")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--careor-predictions", type=Path)
    parser.add_argument("--pom-predictions", type=Path)
    parser.add_argument("--gcn-predictions", type=Path, help="Use fresh GCN predictions instead of archived per-label metrics")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--output", type=Path, default=ROOT / "runs/label_frequency")
    args = parser.parse_args(argv)
    seeds = parse_seeds(args.seeds)
    context = load_context("random")
    paths = {"careor": args.careor_predictions, "mpnn_pom": args.pom_predictions}
    predictions = {model: load_predictions(context, model, path, seeds) for model, path in paths.items()}
    gcn_metrics = None
    if args.gcn_predictions is not None:
        predictions["gcn"] = load_predictions(context, "gcn", args.gcn_predictions, seeds)
    else:
        c.require(c.sha(PREDICTIONS) == settings()["assets"]["analysis_predictions"]["sha256"], "Analysis predictions differ")
        with np.load(PREDICTIONS, allow_pickle=False) as archive:
            saved_seeds = archive["seeds"].tolist()
            gcn_metrics = archive["random__gcn_label_metrics"][[saved_seeds.index(seed) for seed in seeds]]
    paths["gcn"] = args.gcn_predictions
    report, by_seed, per_label = analyze(context, predictions, seeds, gcn_metrics)
    report["inputs"] = input_provenance(context, paths)
    report["gcn_source"] = "archived_per_label_metrics" if args.gcn_predictions is None else "external_predictions"
    args.output.mkdir(parents=True, exist_ok=True)
    c.write(args.output / "summary.json", report)
    write_csv(args.output / "by_seed.csv", by_seed)
    write_csv(args.output / "per_label.csv", per_label)
    plot_report(report, args.output)
    print("Label-frequency results: " + str(args.output.resolve()))


if __name__ == "__main__":
    main()

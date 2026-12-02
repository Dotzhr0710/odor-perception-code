"""Chemical distance, family, Top-3 and positive-support analyses."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from real.tools import runtime as c
from real.tools.chemical_families import family_memberships, specification
from real.tools.prediction_analysis import (ROOT, SEEDS, METRICS, EPS, input_provenance,
    load_context, load_predictions, per_label_areas, seed_stats, settings, top3,
    parse_seeds, write_csv)


def nearest_similarity(context, fingerprints=None):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    if fingerprints is None:
        spec = settings()["geometry"]
        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=spec["morgan_radius"], fpSize=spec["morgan_bits"], includeChirality=spec["use_chirality"])
        fingerprints = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in context["smiles"]]
    train = [fingerprints[int(i)] for i in context["train_indices"]]
    values = np.asarray([max(DataStructs.BulkTanimotoSimilarity(fingerprints[int(i)], train))
                         for i in context["indices"]])
    return values, fingerprints


def compare_label_arrays(care, pom):
    delta = care - pom
    result = {}
    for col, metric in enumerate(METRICS):
        per_seed = delta[:, :, col].mean(1)
        per_label = delta[:, :, col].mean(0)
        result[metric] = {"careor": seed_stats(care[:, :, col].mean(1)),
                          "mpnn_pom": seed_stats(pom[:, :, col].mean(1)),
                          "delta": seed_stats(per_seed),
                          "positive_seeds": int((per_seed > EPS).sum()),
                          "labels_higher": int((per_label > EPS).sum()),
                          "labels_lower": int((per_label < -EPS).sum())}
    return result


def metric_arrays(predictions, truth, rows, seeds):
    values, indices = [], None
    for seed in seeds:
        current, use = per_label_areas(predictions[seed][rows], truth[rows])
        selected = np.flatnonzero(use)
        c.require(indices is None or np.array_equal(selected, indices), "Eligible labels differ")
        indices = selected
        values.append(current[use])
    return np.stack(values), indices


def flatten_metrics(record, comparison):
    for metric, entry in comparison.items():
        for name in ("careor", "mpnn_pom", "delta"):
            for stat in ("mean", "std"):
                record[name + "_" + metric + "_" + stat] = entry[name][stat]
        record["positive_seeds_" + metric] = entry["positive_seeds"]
        record["labels_higher_" + metric] = entry["labels_higher"]
        record["labels_lower_" + metric] = entry["labels_lower"]
    return record


def build_report(context, predictions, similarity, seeds):
    spec = specification()
    truth = context["truth"]
    membership = family_memberships(context["smiles"], context["indices"], spec["families"])
    train_membership = family_memberships(context["smiles"], context["train_indices"], spec["families"])
    families, strata, tops, top_labels, seed_rows, family_details = [], [], [], [], [], {}
    groups = [(rule["family"], membership[rule["family"]]) for rule in spec["families"]]
    groups.append(("overall", np.ones(len(truth), dtype=bool)))
    overall = None
    for name, rows in groups:
        care, labels = metric_arrays(predictions["careor"], truth, rows, seeds)
        pom, _ = metric_arrays(predictions["mpnn_pom"], truth, rows, seeds)
        if name != "overall" and (rows.sum() < spec["minimum_molecules"] or len(labels) < spec["minimum_evaluable_labels"]):
            continue
        comparison = compare_label_arrays(care, pom)
        positive_counts = (truth[rows][:, labels] == 1).sum(0)
        meta = {"family": name, "test_molecules": int(rows.sum()), "evaluable_labels": len(labels),
                "median_nearest_training_tanimoto": float(np.median(similarity[rows])),
                "single_positive_labels": int((positive_counts == 1).sum())}
        if name != "overall":
            meta["training_molecules"] = int(train_membership[name].sum())
        families.append(flatten_metrics(dict(meta), comparison))
        family_details[name] = {**meta, "eligible_task_indices": labels.tolist(), "metrics": comparison}
        for col, seed in enumerate(seeds):
            for j, metric in enumerate(METRICS):
                seed_rows.append({"family": name, "seed": seed, "metric": metric,
                                  "careor": float(care[col, :, j].mean()), "mpnn_pom": float(pom[col, :, j].mean()),
                                  "delta": float((care[col, :, j] - pom[col, :, j]).mean())})
        for tag, selected in (("one_positive", positive_counts == 1), ("at_least_two_positives", positive_counts >= 2)):
            if not selected.any():
                continue
            row = {"family": name, "group": tag, "labels": int(selected.sum())}
            flatten_metrics(row, compare_label_arrays(care[:, selected], pom[:, selected]))
            delta = (care - pom).mean(0)
            for j, metric in enumerate(METRICS):
                row["contribution_to_family_" + metric] = float(delta[selected, j].sum() / len(labels))
            strata.append(row)
        top_values = {}
        for model in ("careor", "mpnn_pom"):
            counts = []
            for seed in seeds:
                count, used = top3(predictions[model][seed][rows], truth[rows])
                counts.append(count)
            top_values[model] = np.stack(counts)
        top_record = {"family": name, "molecules": int(rows.sum()), "labels": len(used)}
        for model in ("careor", "mpnn_pom"):
            summary = seed_stats(top_values[model].mean(1))
            top_record[model + "_mean"], top_record[model + "_std"] = summary["mean"], summary["std"]
        top_delta = top_values["careor"] - top_values["mpnn_pom"]
        top_record["delta_mean"] = float(top_delta.mean())
        top_record["positive_seeds"] = int((top_delta.mean(1) > EPS).sum())
        tops.append(top_record)
        for j, task in enumerate(used):
            top_labels.append({"family": name, "task_index": int(task), "task_name": context["task_names"][task],
                               "positive_molecules": int((truth[rows, task] == 1).sum()),
                               "careor_mean": float(top_values["careor"][:, j].mean()),
                               "mpnn_pom_mean": float(top_values["mpnn_pom"][:, j].mean()),
                               "delta_mean": float(top_delta[:, j].mean())})
        if name == "overall":
            overall = {"test_molecules": len(truth), "evaluable_labels": len(labels), "metrics": comparison}
    retained = [row for row in families if row["family"] != "overall"]
    c.require(len(retained) == 12, "Chemical-family inclusion differs from the manuscript")
    correlations = {}
    for metric in METRICS:
        for feature in ("median_nearest_training_tanimoto", "training_molecules"):
            rho, p = spearmanr([row[feature] for row in retained], [row["delta_" + metric + "_mean"] for row in retained])
            correlations[metric + "_vs_" + feature] = {"rho": float(rho), "p": float(p)}
    order = np.argsort(similarity, kind="stable")
    bins = []
    for rank, part in enumerate(np.array_split(order, settings()["geometry"]["similarity_bins"]), start=1):
        rows = np.zeros(len(truth), dtype=bool)
        rows[part] = True
        care, labels = metric_arrays(predictions["careor"], truth, rows, seeds)
        pom, _ = metric_arrays(predictions["mpnn_pom"], truth, rows, seeds)
        bins.append({"rank_from_most_distant": rank, "molecules": len(part), "evaluable_labels": len(labels),
                     "similarity_min": float(similarity[part].min()), "similarity_median": float(np.median(similarity[part])),
                     "similarity_max": float(similarity[part].max()), "dataset_indices": context["indices"][part].tolist(),
                     "metrics": compare_label_arrays(care, pom)})
    return {"seeds": list(seeds), "overall": overall, "families": family_details,
            "family_spearman": correlations, "similarity_bins": bins}, {
                "family_summary": families, "family_strata": strata, "top3_summary": tops,
                "top3_per_label": top_labels, "family_by_seed": seed_rows}


def plots(output, distributions, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for name, values in distributions.items():
        ax.hist(values, bins=np.linspace(0, 1, 26), density=True, alpha=.45, label=name)
        ax.axvline(np.median(values), linestyle="--", linewidth=1)
    ax.set(xlabel="Nearest-training Tanimoto similarity", ylabel="Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "nearest_training_similarity.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, metric in zip(axes, METRICS):
        for i, row in enumerate(report["similarity_bins"]):
            values = row["metrics"][metric]["delta"]["per_seed"]
            ax.scatter(np.full(len(values), i), values, s=20)
            ax.plot([i - .15, i + .15], [np.mean(values)] * 2, color="black")
        ax.axhline(0, color="grey", linewidth=.7)
        ax.set(xticks=[0, 1, 2], xticklabels=["Low", "Intermediate", "High"],
               xlabel="Similarity to training set", ylabel="CaReOR minus MPNN-POM: " + metric)
    fig.tight_layout()
    fig.savefig(output / "performance_by_similarity.svg")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--careor-predictions", type=Path, help="Completed chemical-cluster run directory")
    parser.add_argument("--pom-predictions", type=Path, help="Aligned MPNN-POM prediction directory")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--output", type=Path, default=ROOT / "runs/chemical_generalization")
    args = parser.parse_args(argv)
    seeds = parse_seeds(args.seeds)
    context = load_context("chemical_cluster")
    similarity, fps = nearest_similarity(context)
    random = load_context("random")
    random_similarity, _ = nearest_similarity(random, fps)
    distributions = {"random": random_similarity, "chemical_cluster": similarity}
    paths = {"careor": args.careor_predictions, "mpnn_pom": args.pom_predictions}
    predictions = {name: load_predictions(context, name, path, seeds) for name, path in paths.items()}
    report, tables = build_report(context, predictions, similarity, seeds)
    report["inputs"] = input_provenance(context, paths)
    report["similarity_distributions"] = {name: {"molecules": len(values), "median": float(np.median(values)),
                                                "mean": float(values.mean()), "min": float(values.min()), "max": float(values.max())}
                                            for name, values in distributions.items()}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    c.write(output / "summary.json", report)
    for name, records in tables.items():
        write_csv(output / (name + ".csv"), records)
    bin_rows = []
    for row in report["similarity_bins"]:
        for i, seed in enumerate(seeds):
            bin_rows.append({"rank_from_most_distant": row["rank_from_most_distant"], "seed": seed,
                             "molecules": row["molecules"], "evaluable_labels": row["evaluable_labels"],
                             **{name + "_" + metric: row["metrics"][metric][name]["per_seed"][i]
                                for name in ("careor", "mpnn_pom", "delta") for metric in METRICS}})
    write_csv(output / "similarity_by_seed.csv", bin_rows)
    write_csv(output / "nearest_training_similarity.csv", [
        {"split": split, "dataset_index": int(idx), "similarity": float(value)}
        for split, ctx, values in (("random", random, random_similarity), ("chemical_cluster", context, similarity))
        for idx, value in zip(ctx["indices"], values)])
    plots(output, distributions, report)
    print("Chemical generalization results: " + str(output))


if __name__ == "__main__":
    main()

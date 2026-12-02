"""Shared, CPU-compatible inputs and metrics for the manuscript analyses."""
import csv
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from real.tools import runtime as c

ROOT = c.ROOT
PREDICTIONS = ROOT / "data/analysis_predictions.npz"
SEEDS = (7, 32, 42, 63)
METRICS = ("roc_auc", "pr_auc")
EPS = 1e-12


def settings():
    return c.read(ROOT / "data/configures/analyses.json")


def load_context(split):
    """Read structures/annotations and the same fixed rows used by training."""
    protocol = c.protocol()
    source = ROOT / protocol["dataset"]
    c.require(c.sha(source) == protocol["dataset_sha256"], "GS-LF source differs")
    frame = pd.read_csv(source)
    excluded = {"Stimulus", "CID", "IUPACName", "MolecularWeight", "name", "IsomericSMILES"}
    tasks = [name for name in frame if name not in excluded]
    truth = frame[tasks].to_numpy(dtype=np.float32)
    c.require(truth.shape == (5862, 152) and np.isin(truth[np.isfinite(truth)], [0, 1]).all(),
              "Unexpected GS-LF annotations")
    if split == "random":
        order = np.random.RandomState(protocol["split_seed"]).permutation(len(frame))
        train, val, test = np.split(order, [int(len(frame) * .8), int(len(frame) * .8) + int(len(frame) * .1)])
        for name, ids in zip(("train", "val", "test"), (train, val, test)):
            import hashlib
            c.require(hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() == protocol["split_hashes"][name],
                      "Random split differs: " + name)
    elif split == "chemical_cluster":
        spec = protocol["chemical_cluster_split"]
        path = ROOT / spec["path"]
        c.require(c.sha(path) == spec["sha256"], "Chemical-cluster split differs")
        manifest = c.read(path)
        train, val, test = [np.asarray(manifest["splits"][name]["indices"], dtype=np.int64)
                            for name in ("train", "val", "test")]
    else:
        raise ValueError("Unknown split: " + split)
    return {"split": split, "task_names": tasks, "all_truth": truth,
            "truth": truth[test], "indices": test, "train_indices": train,
            "val_indices": val, "smiles": frame["IsomericSMILES"].tolist()}


def eligible_labels(truth):
    return (truth == 1).any(0) & (truth == 0).any(0)


def per_label_areas(scores, truth):
    """Observed labels only; tied thresholds and trapezoidal PR integration."""
    c.require(scores.shape == truth.shape and scores.ndim == 2, "Prediction shape differs")
    values = np.full((truth.shape[1], 2), np.nan, dtype=np.float64)
    use = eligible_labels(truth)
    for col in np.flatnonzero(use):
        seen = np.isfinite(truth[:, col])
        target, score = truth[seen, col], scores[seen, col]
        precision, recall, _ = precision_recall_curve(target, score)
        values[col] = roc_auc_score(target, score), auc(recall, precision)
    return values, use


def top3(scores, truth):
    """Expected number of true positives in three slots, sharing boundary ties."""
    seen = np.isfinite(truth)
    use = eligible_labels(truth) & (seen.sum(0) >= 3)
    selected = np.flatnonzero(use)
    if not len(selected):
        return np.empty(0, dtype=float), selected
    ranked = np.where(seen[:, use], scores[:, use], -np.inf)
    edge = np.partition(ranked, -3, axis=0)[-3:-2]
    above, tied = ranked > edge, ranked == edge
    positive = truth[:, use] == 1
    count = ((above & positive).sum(0) +
             (tied & positive).sum(0) * (3 - above.sum(0)) / tied.sum(0))
    return count, selected


def seed_stats(values):
    values = np.asarray(values, dtype=np.float64)
    c.require(values.ndim == 1 and len(values) and np.isfinite(values).all(), "Invalid seed metrics")
    return {"mean": float(values.mean()), "std": float(values.std(ddof=0)), "per_seed": values.tolist()}


def validate_predictions(scores, indices, tasks, context, labels=None, masks=None):
    c.require(np.array_equal(indices, context["indices"]), "Prediction molecule order differs")
    c.require(list(tasks) == context["task_names"], "Prediction label order differs")
    c.require(scores.shape == context["truth"].shape and np.isfinite(scores).all()
              and (scores >= 0).all() and (scores <= 1).all(), "Invalid prediction probabilities")
    if labels is not None:
        target = np.where(masks > 0, labels, np.nan) if masks is not None else labels
        c.require(np.array_equal(np.nan_to_num(target, nan=-1),
                                 np.nan_to_num(context["truth"], nan=-1)), "Prediction annotations differ")


def load_predictions(context, model, path=None, seeds=SEEDS):
    """Use bundled reference predictions or aligned per-seed prediction files."""
    seeds = tuple(seeds)
    if path is None:
        spec = settings()["assets"]["analysis_predictions"]
        c.require(c.sha(PREDICTIONS) == spec["sha256"], "Analysis prediction source differs")
        split = context["split"]
        with np.load(PREDICTIONS, allow_pickle=False) as archive:
            saved_seeds = archive["seeds"].tolist()
            ids, tasks = archive[split + "__indices"], archive["task_names"].tolist()
            truth = archive[split + "__truth"]
            stack = archive[split + "__" + model]
            result = {}
            for seed in seeds:
                c.require(seed in saved_seeds, "Seed absent from reference predictions")
                scores = stack[saved_seeds.index(seed)]
                validate_predictions(scores, ids, tasks, context, truth)
                result[seed] = scores.copy()
            return result
    path = Path(path)
    files = sorted(path.rglob("test_predictions.npz")) if path.is_dir() else [path]
    found = {}
    for file in files:
        with np.load(file, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if "probabilities" in arrays:
            scores = arrays["probabilities"]
        elif "test_probabilities" in arrays:
            scores = arrays["test_probabilities"]
        else:
            scores = expit(np.asarray(arrays["logits"], dtype=np.float64))
        c.require({"indices", "task_names", "labels", "masks"} <= set(arrays),
                  "External predictions require indices, task_names, labels and masks")
        config_file = file.parent / "run_config.json"
        config = c.read(config_file) if config_file.is_file() else {}
        match = re.search(r"seed_(\d+)", str(file))
        seed = int(arrays["seed"]) if "seed" in arrays else config.get("seed", int(match[1]) if match else None)
        c.require(seed is not None, "Prediction seed metadata missing")
        if seed not in seeds:
            continue
        c.require(config.get("split_name", context["split"]) == context["split"], "Prediction split differs")
        c.require(seed not in found, "Multiple prediction files for seed " + str(seed))
        validate_predictions(scores, arrays["indices"], arrays["task_names"].tolist(), context,
                             arrays["labels"], arrays["masks"])
        found[seed] = scores
    c.require(set(found) == set(seeds), "Prediction seeds differ from requested seeds")
    return found


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def parse_seeds(value):
    seeds = tuple(int(item) for item in value.split(","))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct training seeds")
    return seeds


def input_provenance(context, paths):
    return {"split": context["split"], "dataset_sha256": c.protocol()["dataset_sha256"],
            "prediction_inputs": {model: {"source": "bundled_reference" if path is None else "external_predictions",
                                          "path": PREDICTIONS.name if path is None else str(Path(path))}
                                  for model, path in paths.items()},
            "reference_predictions_sha256": c.sha(PREDICTIONS) if any(p is None for p in paths.values()) else None}

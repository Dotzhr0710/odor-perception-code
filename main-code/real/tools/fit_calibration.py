"""Refit the fixed molecular calibration from the released M2OR assay arrays.

The fit contains seven molecular terms, a global intercept, and one indicator
for each receptor. Only the seven molecular coefficients enter downstream
calibration: b = 0.5 * tanh(((d - mean) / scale) @ weights).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import warnings

import numpy as np
from scipy import sparse
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
PROPERTIES = ["MW", "MolLogP", "TPSA", "HBD", "HBA", "RotB", "Ring"]
DEFAULT_INPUT = ROOT / "data" / "calibration_inputs.npz"
DEFAULT_OUTPUT = ROOT / "runs" / "calibration" / "calibration.json"
INPUT_KEYS = {"properties", "m2or_x", "mi", "ri", "y", "n_receptors", "source_input_sha256"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_inputs(arrays):
    if set(arrays) != INPUT_KEYS:
        raise ValueError("Unexpected calibration input fields")
    if arrays["properties"].tolist() != PROPERTIES:
        raise ValueError("Molecular property order differs from the published model")
    x, mi, ri, y = (arrays[key] for key in ("m2or_x", "mi", "ri", "y"))
    if x.shape != (596, 7) or x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError("Expected 596 finite, float64 seven-property molecular rows")
    if any(v.shape != (46386,) for v in (mi, ri, y)):
        raise ValueError("Expected 46,386 aligned measured assay rows")
    if any(not np.issubdtype(v.dtype, np.integer) for v in (mi, ri, y)):
        raise ValueError("Assay indices and binary responses must use integer arrays")
    count = arrays["n_receptors"]
    if count.shape != () or not np.issubdtype(count.dtype, np.integer) or int(count) != 1233:
        raise ValueError("Expected 1,233 receptors in the fitting design")
    if not np.array_equal(np.unique(mi), np.arange(596)):
        raise ValueError("Molecule indices must cover the 596 molecular rows exactly")
    if not np.array_equal(np.unique(ri), np.arange(1233)):
        raise ValueError("Receptor indices must cover the 1,233 receptor columns exactly")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Measured responses must contain only binary values 0 and 1")
    if len(np.unique(mi.astype(np.int64) * 1233 + ri)) != len(mi):
        raise ValueError("Duplicate measured molecule-receptor pairs")
    source_hash = str(arrays["source_input_sha256"].item())
    if len(source_hash) != 64 or any(c not in "0123456789abcdef" for c in source_hash):
        raise ValueError("Invalid numerical source archive fingerprint")


def load_inputs(path=DEFAULT_INPUT):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    validate_inputs(arrays)
    return arrays


def fit_calibration(arrays, input_sha256=None):
    validate_inputs(arrays)
    x, mi, ri, y = (arrays[key] for key in ("m2or_x", "mi", "ri", "y"))
    # Each distinct measured molecule contributes once to normalization.
    # Assay rows subsequently receive equal weight in the logistic regression.
    scaler = StandardScaler().fit(x[np.unique(mi)])
    z = scaler.transform(x)
    receptor_ids = sparse.csr_matrix(
        (np.ones(len(mi)), (np.arange(len(mi)), ri)), shape=(len(mi), 1233))
    design = sparse.hstack([sparse.csr_matrix(z[mi]), receptor_ids], format="csr")
    regression = LogisticRegression(
        C=1.0, penalty="l2", solver="lbfgs", max_iter=3000, tol=1e-6,
        fit_intercept=True, class_weight=None)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        regression.fit(design, y)
    result = {
        "properties": PROPERTIES,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": regression.coef_[0][:7].tolist(),
        "beta": 0.5,
        "std_ddof": 0,
        "normalization_scope": "distinct_measured_M2OR_molecules",
        "descriptor_clipping": None,
        "measured_pairs": len(mi),
        "measured_unique_molecules": len(np.unique(mi)),
        "receptors_in_design": 1233,
        "positive_rows": int(y.sum()),
        "solver": "lbfgs", "C": 1.0, "penalty": "l2",
        "max_iter": 3000, "tol": 1e-6, "fit_intercept": True,
        "class_weight": None,
        "n_iter": int(regression.n_iter_[0]),
        "regression_design": "standardized_molecular_properties_and_receptor_indicators",
        "penalty_scope": "molecular_coefficients_and_receptor_indicators",
        "global_intercept_penalized": False,
        "transferred_terms": "seven_molecular_coefficients_only",
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "source_input_sha256": str(arrays["source_input_sha256"].item()),
        "input_shapes": {key: list(arrays[key].shape) for key in ("m2or_x", "mi", "ri", "y")},
        "design_shape": list(design.shape),
    }
    if input_sha256 is not None:
        result["input_sha256"] = input_sha256
    return result


def verify_calibration(result, reference, atol=1e-6, rtol=1e-6):
    """Compare transferred parameters; allow small platform rounding differences."""
    if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
        raise ValueError("Verification tolerances must be finite and nonnegative")
    if reference.get("properties") != PROPERTIES or reference.get("beta") != 0.5:
        raise ValueError("Reference property order or bias bound differs")
    differences, per_property = {}, {}
    for key in ("mean", "scale", "weights"):
        current = np.asarray(result[key], dtype=np.float64)
        expected = np.asarray(reference[key], dtype=np.float64)
        if current.shape != (7,) or expected.shape != (7,):
            raise ValueError("Invalid reference parameter dimensions: " + key)
        if not np.isfinite(current).all() or not np.isfinite(expected).all():
            raise ValueError("Nonfinite calibration parameters: " + key)
        np.testing.assert_allclose(current, expected, atol=atol, rtol=rtol,
                                   err_msg="Calibration refit differs for " + key)
        differences[key] = float(np.max(np.abs(current - expected)))
        per_property[key] = (current - expected).tolist()
    return {"atol": atol, "rtol": rtol, "within_tolerance": True,
            "exact_match": all(value == 0 for value in differences.values()),
            "max_abs_difference": differences, "difference_by_property": per_property}


def check_output_path(output, inputs=DEFAULT_INPUT, reference=None):
    output = Path(output).resolve()
    data = (ROOT / "data").resolve()
    if output == data or data in output.parents:
        raise ValueError("Calibration fitting outputs must be outside the released data directory")
    protected = [Path(inputs).resolve()]
    if reference is not None:
        protected.append(Path(reference).resolve())
    if output in protected:
        raise ValueError("The output must differ from the input and verification reference")
    return output


def save_calibration(result, output=DEFAULT_OUTPUT):
    output = check_output_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp-" + str(os.getpid()))
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(output))
    return output


def ensure_calibration():
    """Fit once when absent; preprocessing and the model share this exact file."""
    digest = sha256(DEFAULT_INPUT)
    if not DEFAULT_OUTPUT.exists():
        save_calibration(fit_calibration(load_inputs(), digest))
    recipe = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    if recipe.get("input_sha256") != digest or recipe.get("properties") != PROPERTIES:
        raise ValueError("Calibration input differs; refit with real.tools.fit_calibration")
    if recipe.get("beta") != 0.5:
        raise ValueError("Unexpected molecular calibration bound")
    for key in ("mean", "scale", "weights"):
        values = np.asarray(recipe[key], dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError("Invalid molecular calibration " + key)
        if key == "scale" and not (values > 0).all():
            raise ValueError("Invalid molecular calibration scale")
    return DEFAULT_OUTPUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Released numerical M2OR assay archive")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="JSON output, outside the released data directory")
    parser.add_argument("--verify", type=Path,
                        help="Optional external reference JSON for numerical comparison")
    parser.add_argument("--atol", type=float, default=1e-6,
                        help="Explicit absolute tolerance for --verify (default: 1e-6)")
    parser.add_argument("--rtol", type=float, default=1e-6,
                        help="Explicit relative tolerance for --verify (default: 1e-6)")
    args = parser.parse_args()
    output = check_output_path(args.output, args.input, args.verify)
    result = fit_calibration(load_inputs(args.input), sha256(args.input))
    if args.verify is not None:
        reference = json.loads(args.verify.read_text(encoding="utf-8-sig"))
        verification = verify_calibration(result, reference, atol=args.atol, rtol=args.rtol)
        verification["reference_sha256"] = sha256(args.verify)
        result["verification"] = verification
    save_calibration(result, output)
    print("Fitted {} assay rows over {} molecules and {} receptors ({} iterations).".format(
        result["measured_pairs"], result["measured_unique_molecules"],
        result["receptors_in_design"], result["n_iter"]))
    if "verification" in result:
        print("Verified archived mean, scale and weights (atol={}, rtol={}); maximum absolute differences: ".format(
            args.atol, args.rtol) +
              json.dumps(result["verification"]["max_abs_difference"], sort_keys=True))
    print("Calibration JSON written to " + str(output))


if __name__ == "__main__":
    main()

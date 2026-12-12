"""Paired statistical comparison of Graph/No-Graph models against Direct Dense.

Input JSON files must contain either a list of per-sample records or a
 dictionary with a `per_sample` list. Each record must include `sample_id`,
 `final_pve`, `final_chamfer`, and `final_edge_error`.

Paths can be overridden with environment variables:
  GRAPH_PATH, NO_GRAPH_PATH, DIRECT_PATH, HISTORY_PATH, OUTPUT_PATH
"""

import json
import os
from pathlib import Path

import numpy as np


# -----------------------------------------------------------------------------
# Input/output paths (portable defaults; override through environment variables)
# -----------------------------------------------------------------------------
GRAPH_PATH = Path(os.environ.get(
    "GRAPH_PATH",
    str(Path("results") / "end_to_end" / "final_test_results_v3_silhouette_plus_v6a_corrected.json"),
))

NO_GRAPH_PATH = Path(os.environ.get(
    "NO_GRAPH_PATH",
    str(Path("results") / "no_graph_ablation" / "no_graph_test_results.json"),
))

DIRECT_PATH = Path(os.environ.get(
    "DIRECT_PATH",
    str(Path("results") / "direct_dense_baseline" / "direct_dense_test_results.json"),
))

HISTORY_PATH = Path(os.environ.get(
    "HISTORY_PATH",
    str(Path("results") / "direct_dense_baseline" / "training_history.json"),
))

OUTPUT_PATH = Path(os.environ.get(
    "OUTPUT_PATH",
    str(Path("outputs") / "statistical_analysis" / "paired_comparison_results.json"),
))

N_BOOTSTRAP = 10000
N_PERMUTATION = 20000
SEED = 42

rng = np.random.default_rng(SEED)


def load_json(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Required input file was not found: {path}\n"
            "Set the corresponding environment variable to its location."
        )
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_records(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "per_sample" in data:
        return data["per_sample"]
    raise ValueError("Expected a list of records or a dictionary containing 'per_sample'.")


def make_dict(records):
    result = {}
    for row in records:
        sid = str(row["sample_id"])
        if sid in result:
            raise ValueError(f"Duplicate sample ID: {sid}")
        result[sid] = row
    return result


graph = make_dict(get_records(load_json(GRAPH_PATH)))
no_graph = make_dict(get_records(load_json(NO_GRAPH_PATH)))
direct = make_dict(get_records(load_json(DIRECT_PATH)))

common_ids = set(graph) & set(no_graph) & set(direct)
if not (set(graph) == set(no_graph) == set(direct)):
    raise ValueError("The three test sample sets do not match.")

sample_ids = sorted(common_ids)
if not sample_ids:
    raise ValueError("No common test samples were found.")

print("Matched samples:", len(sample_ids))
print("Three-way sample matching: PASSED")


def bootstrap_ci(d, random_generator):
    n = len(d)
    indices = random_generator.integers(0, n, size=(N_BOOTSTRAP, n))
    means = d[indices].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def permutation_p(d, random_generator):
    observed = abs(d.mean())
    signs = random_generator.choice(
        [-1.0, 1.0], size=(N_PERMUTATION, len(d))
    )
    permuted = np.abs((signs * d).mean(axis=1))
    return (np.sum(permuted >= observed) + 1) / (N_PERMUTATION + 1)


comparisons = [
    ("Graph vs Direct Dense", graph, direct),
    ("No-Graph vs Direct Dense", no_graph, direct),
]

metrics = ["final_pve", "final_chamfer", "final_edge_error"]
statistical_results = []

for comparison_name, model_a, model_b in comparisons:
    print("\n" + "=" * 85)
    print(comparison_name)
    print("=" * 85)

    for metric in metrics:
        try:
            a = np.array([float(model_a[sid][metric]) for sid in sample_ids])
            b = np.array([float(model_b[sid][metric]) for sid in sample_ids])
        except KeyError as exc:
            raise KeyError(f"Missing metric or sample field: {exc}") from exc

        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Non-finite values found for metric '{metric}'.")

        # All listed metrics are error measures: positive b-a means model A is better.
        d = b - a
        ci_low, ci_high = bootstrap_ci(d, rng)
        p = permutation_p(d, rng)
        improvement = 100 * d.mean() / b.mean() if b.mean() != 0 else float("nan")

        result = {
            "comparison": comparison_name,
            "metric": metric,
            "model_a_mean": float(a.mean()),
            "model_b_mean": float(b.mean()),
            "mean_difference": float(d.mean()),
            "ci_lower": float(ci_low),
            "ci_upper": float(ci_high),
            "relative_improvement_percent": float(improvement),
            "permutation_p": float(p),
        }
        statistical_results.append(result)

        print(f"\n{metric}")
        print(f"Model A: {a.mean():.6f} +/- {a.std(ddof=1):.6f}")
        print(f"Model B: {b.mean():.6f} +/- {b.std(ddof=1):.6f}")
        print(f"Mean improvement: {d.mean():.6f}")
        print(f"95% Bootstrap CI: [{ci_low:.6f}, {ci_high:.6f}]")
        print(f"Relative improvement: {improvement:.2f}%")
        print(f"Permutation p-value: {p:.6f}")

        if ci_low > 0:
            print("Conclusion: Model A improvement supported.")
        elif ci_high < 0:
            print("Conclusion: Model B performs better.")
        else:
            print("Conclusion: Difference is inconclusive.")


# -----------------------------------------------------------------------------
# Direct Dense training history audit
# -----------------------------------------------------------------------------
history = load_json(HISTORY_PATH)
if not isinstance(history, list) or not history:
    raise ValueError("Training history must be a non-empty list of epoch records.")

best_row = min(history, key=lambda row: row["val_pve"])
last_row = history[-1]

print("\n" + "=" * 85)
print("DIRECT DENSE TRAINING HISTORY AUDIT")
print("=" * 85)
print("Epochs completed:", len(history))
print("Best validation epoch:", best_row["epoch"])
print("Best validation PVE:", best_row["val_pve"])
print("Last training PVE:", last_row["train_pve"])
print("Last validation PVE:", last_row["val_pve"])
print("Last learning rate:", last_row["learning_rate"])

print("\nSelected epochs:")
selected_epochs = [1, 2, 3, 4, 5, 10, 20, 40, 60, 80, 100]
for row in history:
    if row["epoch"] in selected_epochs:
        print(
            f"Epoch {row['epoch']:3d} | "
            f"Train PVE {row['train_pve']:.6f} | "
            f"Val PVE {row['val_pve']:.6f} | "
            f"LR {row['learning_rate']:.8f}"
        )


# -----------------------------------------------------------------------------
# Save statistical results
# -----------------------------------------------------------------------------
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT_PATH.open("w", encoding="utf-8") as file:
    json.dump(statistical_results, file, indent=4)

print("\nStatistical results saved:")
print(OUTPUT_PATH)

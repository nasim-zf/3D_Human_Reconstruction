"""Paired statistical comparison of Graph and No-Graph test results.

Expected input JSON files contain per-sample records with matching sample_id
values and the metrics listed below. Paths can be overridden with environment
variables GRAPH_RESULTS_PATH, NO_GRAPH_RESULTS_PATH, and OUTPUT_DIR.
"""

import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
GRAPH_PATH = Path(
    os.environ.get(
        "GRAPH_RESULTS_PATH",
        str(
            Path("outputs")
            / "final_end_to_end_v3_v6a_corrected"
            / "final_test_results_v3_silhouette_plus_v6a_corrected.json"
        ),
    )
)

NO_GRAPH_PATH = Path(
    os.environ.get(
        "NO_GRAPH_RESULTS_PATH",
        str(Path("outputs") / "structural_v3_no_graph_ablation" / "no_graph_test_results.json"),
    )
)

OUTPUT_DIR = Path(
    os.environ.get(
        "OUTPUT_DIR",
        str(Path("outputs") / "structural_v3_no_graph_ablation"),
    )
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "paired_statistical_comparison.json"

N_BOOTSTRAP = 10000
N_PERMUTATION = 20000
SEED = 42

rng = np.random.default_rng(SEED)


# -----------------------------------------------------------------------------
# Load and align per-sample results
# -----------------------------------------------------------------------------
def load_per_sample(path):
    if not path.is_file():
        raise FileNotFoundError(f"Results file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        samples = data
    elif isinstance(data, dict):
        samples = None
        for key in ("per_sample", "samples", "results"):
            if key in data and isinstance(data[key], list):
                samples = data[key]
                break

        if samples is None:
            raise ValueError(
                f"Could not find per-sample records in {path}. "
                f"Available keys: {list(data.keys())}"
            )
    else:
        raise TypeError(f"Unexpected JSON structure: {type(data)}")

    return samples


graph_samples = load_per_sample(GRAPH_PATH)
no_graph_samples = load_per_sample(NO_GRAPH_PATH)


def make_sample_dict(samples, model_name):
    result = {}

    for item in samples:
        if "sample_id" not in item:
            raise KeyError(f"'sample_id' missing in {model_name} results.")

        sid = str(item["sample_id"])

        if sid in result:
            raise ValueError(f"Duplicate sample_id {sid} in {model_name} results.")

        result[sid] = item

    return result


graph_dict = make_sample_dict(graph_samples, "Graph")
no_graph_dict = make_sample_dict(no_graph_samples, "No-Graph")

graph_ids = set(graph_dict.keys())
no_graph_ids = set(no_graph_dict.keys())

if graph_ids != no_graph_ids:
    raise ValueError(
        "The test sample IDs do not match!\n"
        f"Only in Graph: {sorted(graph_ids - no_graph_ids)[:10]}\n"
        f"Only in No-Graph: {sorted(no_graph_ids - graph_ids)[:10]}"
    )

sample_ids = sorted(graph_ids)
if not sample_ids:
    raise ValueError("No matched test samples were found.")

print("Matched test samples:", len(sample_ids))
print("Sample ID matching: PASSED")


# -----------------------------------------------------------------------------
# Statistical functions
# -----------------------------------------------------------------------------
def paired_bootstrap_ci(differences, n_bootstrap, rng):
    n = len(differences)
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    bootstrap_means = differences[indices].mean(axis=1)
    lower, upper = np.percentile(bootstrap_means, [2.5, 97.5])
    return lower, upper


def paired_permutation_test(differences, n_permutation, rng):
    observed = abs(np.mean(differences))
    signs = rng.choice([-1.0, 1.0], size=(n_permutation, len(differences)))
    permuted_means = np.abs((signs * differences).mean(axis=1))
    p_value = (np.sum(permuted_means >= observed) + 1) / (n_permutation + 1)
    return p_value


# -----------------------------------------------------------------------------
# Metrics
# Positive difference = Graph has lower error
# -----------------------------------------------------------------------------
metrics = [
    "final_pve",
    "final_chamfer",
    "final_edge_error",
    "anchor_mpjpe",
    "decoder_anchor_consistency",
]

results = []

for metric in metrics:
    graph_values = np.array(
        [float(graph_dict[sid][metric]) for sid in sample_ids], dtype=np.float64
    )
    no_graph_values = np.array(
        [float(no_graph_dict[sid][metric]) for sid in sample_ids], dtype=np.float64
    )

    if not np.all(np.isfinite(graph_values)) or not np.all(np.isfinite(no_graph_values)):
        raise ValueError(f"Non-finite values detected for metric: {metric}")

    # Positive values indicate improvement by Graph.
    differences = no_graph_values - graph_values

    mean_graph = graph_values.mean()
    std_graph = graph_values.std(ddof=1) if len(graph_values) > 1 else 0.0

    mean_no_graph = no_graph_values.mean()
    std_no_graph = no_graph_values.std(ddof=1) if len(no_graph_values) > 1 else 0.0

    mean_difference = differences.mean()

    ci_low, ci_high = paired_bootstrap_ci(differences, N_BOOTSTRAP, rng)
    permutation_p = paired_permutation_test(differences, N_PERMUTATION, rng)

    try:
        wilcoxon_p = wilcoxon(
            differences,
            alternative="two-sided",
            zero_method="wilcox",
        ).pvalue
    except ValueError:
        wilcoxon_p = np.nan

    relative_improvement = (
        100.0 * mean_difference / mean_no_graph
        if mean_no_graph != 0
        else np.nan
    )

    results.append(
        {
            "metric": metric,
            "graph_mean": float(mean_graph),
            "graph_std": float(std_graph),
            "no_graph_mean": float(mean_no_graph),
            "no_graph_std": float(std_no_graph),
            "mean_improvement": float(mean_difference),
            "ci_lower": float(ci_low),
            "ci_upper": float(ci_high),
            "relative_improvement_percent": float(relative_improvement),
            "permutation_p": float(permutation_p),
            "wilcoxon_p": float(wilcoxon_p),
        }
    )


# -----------------------------------------------------------------------------
# Print results
# -----------------------------------------------------------------------------
print("\n" + "=" * 105)
print("PAIRED STATISTICAL COMPARISON: GRAPH vs NO-GRAPH")
print("=" * 105)

for result in results:
    print(f"\nMetric: {result['metric']}")
    print(
        f"Graph:       {result['graph_mean']:.6f} "
        f"+/- {result['graph_std']:.6f}"
    )
    print(
        f"No-Graph:    {result['no_graph_mean']:.6f} "
        f"+/- {result['no_graph_std']:.6f}"
    )
    print(f"Improvement: {result['mean_improvement']:.6f}")
    print(
        "95% Bootstrap CI: "
        f"[{result['ci_lower']:.6f}, {result['ci_upper']:.6f}]"
    )
    print(f"Relative improvement: {result['relative_improvement_percent']:.2f}%")
    print(f"Permutation p-value: {result['permutation_p']:.6f}")
    print(f"Wilcoxon p-value:    {result['wilcoxon_p']:.6f}")

    if result["ci_lower"] > 0:
        print("Bootstrap interpretation: Graph improvement supported.")
    elif result["ci_upper"] < 0:
        print("Bootstrap interpretation: No-Graph performs better.")
    else:
        print("Bootstrap interpretation: CI includes zero; improvement is inconclusive.")


# -----------------------------------------------------------------------------
# Save results
# -----------------------------------------------------------------------------
with OUTPUT_PATH.open("w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, allow_nan=True)

print("\nResults saved to:")
print(OUTPUT_PATH)

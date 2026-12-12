"""Inspect and compare saved V3 and V3+V6-A evaluation JSON results.

Configure OLD_RESULT_PATH and NEW_RESULT_PATH with environment variables,
 or edit the relative defaults below to match the repository layout.
"""

import json
import os
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

OLD_RESULT_PATH = Path(
    os.environ.get(
        "OLD_RESULT_PATH",
        Path("results") / "structural_v3_silhouette" / "test_evaluation"
        / "v3_silhouette_test_results.json",
    )
)

NEW_RESULT_PATH = Path(
    os.environ.get(
        "NEW_RESULT_PATH",
        Path("results") / "final_end_to_end_v3_silhouette_v6a"
        / "final_test_results_v3_silhouette_plus_v6a.json",
    )
)


# ============================================================
# LOAD RESULTS
# ============================================================

for label, path in (
    ("OLD_RESULT_PATH", OLD_RESULT_PATH),
    ("NEW_RESULT_PATH", NEW_RESULT_PATH),
):
    if not path.is_file():
        raise FileNotFoundError(
            f"{label} does not exist: {path}\n"
            f"Set the {label} environment variable to the correct JSON path."
        )

with OLD_RESULT_PATH.open("r", encoding="utf-8") as f:
    old = json.load(f)

with NEW_RESULT_PATH.open("r", encoding="utf-8") as f:
    new = json.load(f)


# ============================================================
# TOP-LEVEL KEYS AND SUMMARY
# ============================================================

print("OLD RESULT KEYS:", list(old.keys()))
print("NEW RESULT KEYS:", list(new.keys()))

print("\nOLD RESULT SUMMARY:")
for key, value in old.items():
    if not isinstance(value, (list, dict)):
        print(key, ":", value)

print("\nNEW RESULT SUMMARY:")
for key, value in new.items():
    if not isinstance(value, (list, dict)):
        print(key, ":", value)


# ============================================================
# PER-SAMPLE STRUCTURE
# ============================================================

print("\nOLD PER-SAMPLE STRUCTURE:")
if "per_sample" in old:
    if old["per_sample"]:
        print(old["per_sample"][0])
    else:
        print("The 'per_sample' list is empty.")
elif "results" in old:
    if old["results"]:
        print(old["results"][0])
    else:
        print("The 'results' list is empty.")
else:
    print("Neither 'per_sample' nor 'results' exists in the old JSON.")

print("\nNEW PER-SAMPLE STRUCTURE:")
if "per_sample" not in new:
    raise KeyError("The new results JSON does not contain 'per_sample'.")
if not new["per_sample"]:
    raise ValueError("The 'per_sample' list in the new results JSON is empty.")
print(new["per_sample"][0])


# ============================================================
# NEW ANCHOR MPJPE STATISTICS
# ============================================================

print("\nNEW ANCHOR MPJPE:")
values = [sample["anchor_mpjpe"] for sample in new["per_sample"]]

if not values:
    raise ValueError("No anchor_mpjpe values were found.")

print("Mean:", np.mean(values))
print("Std:", np.std(values))
print("Min:", np.min(values))
print("Max:", np.max(values))

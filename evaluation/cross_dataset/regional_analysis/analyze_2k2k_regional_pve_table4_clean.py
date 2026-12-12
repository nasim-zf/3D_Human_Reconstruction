import json
import csv
from pathlib import Path

import numpy as np
import trimesh
from tqdm import tqdm


# Repository-relative defaults; override with environment variables when needed.
import os

ROOT = Path(os.environ.get(
    "ROOT", str(Path("results") / "cross_dataset" / "2k2k_coordinate_fixed")
))
PRED_DIR = Path(os.environ.get("PRED_DIR", str(ROOT / "predictions")))
RESULTS_JSON = Path(os.environ.get(
    "RESULTS_JSON", str(ROOT / "2k2k_coordinate_corrected_results.json")
))
REFERENCE_MESH = Path(os.environ.get(
    "REFERENCE_MESH",
    str(Path("data") / "meshes" / "smplx" / "0545" / "mesh_smplx.obj")
))
OUTPUT_DIR = Path(os.environ.get(
    "OUTPUT_DIR", str(ROOT / "table4_regional_analysis")
))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_N = 90
EXPECTED_PVE_MEAN = 0.114793
EXPECTED_PVE_STD = 0.041515
TOLERANCE = 0.0002

with open(RESULTS_JSON, "r", encoding="utf-8") as f:
    results = json.load(f)

test_ids = [str(x).strip() for x in results["independent_test_subject_ids"]]

if len(test_ids) != EXPECTED_N:
    raise RuntimeError(
        f"Expected {EXPECTED_N} independent subjects, found {len(test_ids)}"
    )

reference = trimesh.load(
    str(REFERENCE_MESH),
    process=False,
    force="mesh"
)

faces = np.asarray(reference.faces, dtype=np.int64)

if len(faces) == 0:
    raise RuntimeError("Reference mesh has no faces.")

if reference.vertices.shape[0] != 10475:
    raise RuntimeError(
        f"Reference mesh vertex count is {len(reference.vertices)}, expected 10475."
    )

npz_files = list(PRED_DIR.glob("*.npz"))
npz_by_id = {}

for path in npz_files:
    with np.load(path, allow_pickle=False) as data:
        if "subject_id" not in data.files:
            continue

        sid = str(np.asarray(data["subject_id"]).item()).strip()
        npz_by_id[sid] = path

missing = [sid for sid in test_ids if sid not in npz_by_id]

if missing:
    raise FileNotFoundError(
        f"Missing NPZ files for {len(missing)} independent subjects: {missing[:15]}"
    )

if len(set(test_ids)) != EXPECTED_N:
    raise RuntimeError("Duplicate subject IDs found in independent test list.")

sample_rows = []

for sid in tqdm(test_ids, desc="Regional PVE analysis"):

    npz_path = npz_by_id[sid]

    with np.load(npz_path, allow_pickle=False) as data:

        required = ["pred_vertices", "gt_vertices", "subject_id"]

        missing_keys = [k for k in required if k not in data.files]

        if missing_keys:
            raise KeyError(f"{sid}: missing NPZ keys: {missing_keys}")

        stored_sid = str(np.asarray(data["subject_id"]).item()).strip()

        if stored_sid != sid:
            raise RuntimeError(
                f"Subject ID mismatch: expected {sid}, found {stored_sid}"
            )

        pred = np.asarray(data["pred_vertices"], dtype=np.float64)
        gt = np.asarray(data["gt_vertices"], dtype=np.float64)

    if pred.shape != (10475, 3):
        raise RuntimeError(f"{sid}: invalid prediction shape {pred.shape}")

    if gt.shape != (10475, 3):
        raise RuntimeError(f"{sid}: invalid ground-truth shape {gt.shape}")

    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise RuntimeError(f"{sid}: NaN or Inf found in mesh coordinates.")

    if faces.max() >= len(gt):
        raise RuntimeError(f"{sid}: reference topology is incompatible with mesh.")

    vertex_error = np.linalg.norm(pred - gt, axis=1)

    mesh = trimesh.Trimesh(
        vertices=gt,
        faces=faces,
        process=False
    )

    trimesh.repair.fix_normals(mesh, multibody=True)

    if mesh.is_winding_consistent and mesh.volume < 0:
        mesh.invert()

    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)

    if normals.shape != (10475, 3):
        raise RuntimeError(f"{sid}: invalid vertex-normal shape.")

    normal_lengths = np.linalg.norm(normals, axis=1)

    if np.any(normal_lengths < 1e-12):
        raise RuntimeError(f"{sid}: zero-length vertex normals detected.")

    normals = normals / normal_lengths[:, None]

    camera_vectors = -gt
    camera_distances = np.linalg.norm(camera_vectors, axis=1)

    if np.any(camera_distances < 1e-12):
        raise RuntimeError(f"{sid}: vertex located at camera origin.")

    camera_directions = camera_vectors / camera_distances[:, None]

    facing_score = np.einsum(
        "ij,ij->i",
        normals,
        camera_directions
    )

    front_mask = (gt[:, 2] > 0) & (facing_score > 0)
    back_mask = ~front_mask

    if front_mask.sum() == 0 or back_mask.sum() == 0:
        raise RuntimeError(
            f"{sid}: empty front-facing or back-facing vertex region."
        )

    all_pve = float(vertex_error.mean())
    front_pve = float(vertex_error[front_mask].mean())
    back_pve = float(vertex_error[back_mask].mean())

    sample_rows.append({
        "subject_id": sid,
        "PVE_All": all_pve,
        "PVE_FrontFacing": front_pve,
        "PVE_BackFacing": back_pve,
        "Num_All": int(len(vertex_error)),
        "Num_FrontFacing": int(front_mask.sum()),
        "Num_BackFacing": int(back_mask.sum()),
        "FrontFacing_Ratio": float(front_mask.mean()),
        "BackFacing_Ratio": float(back_mask.mean())
    })


all_values = np.asarray([r["PVE_All"] for r in sample_rows])
front_values = np.asarray([r["PVE_FrontFacing"] for r in sample_rows])
back_values = np.asarray([r["PVE_BackFacing"] for r in sample_rows])

all_mean = float(all_values.mean())
all_std = float(all_values.std(ddof=1))

front_mean = float(front_values.mean())
front_std = float(front_values.std(ddof=1))

back_mean = float(back_values.mean())
back_std = float(back_values.std(ddof=1))

back_higher_count = int(np.sum(back_values > front_values))
back_higher_percentage = 100.0 * back_higher_count / EXPECTED_N

print("\n" + "=" * 65)
print("TABLE 4 - REGIONAL PVE ANALYSIS")
print("=" * 65)

print(f"Independent subjects: {len(sample_rows)}")
print(f"All vertices:          {all_mean:.6f} ± {all_std:.6f}")
print(f"Front-facing:          {front_mean:.6f} ± {front_std:.6f}")
print(f"Back-facing:           {back_mean:.6f} ± {back_std:.6f}")
print(
    f"Back-facing PVE higher: {back_higher_count}/{EXPECTED_N} "
    f"({back_higher_percentage:.2f}%)"
)

print("\nValidation against final Table 3 PVE:")
print(f"Expected mean: {EXPECTED_PVE_MEAN:.6f}")
print(f"Computed mean: {all_mean:.6f}")
print(f"Expected std:  {EXPECTED_PVE_STD:.6f}")
print(f"Computed std:  {all_std:.6f}")

if abs(all_mean - EXPECTED_PVE_MEAN) > TOLERANCE:
    raise RuntimeError(
        "Overall PVE mean does not match final Table 3. "
        "Do not use these regional results."
    )

if abs(all_std - EXPECTED_PVE_STD) > TOLERANCE:
    raise RuntimeError(
        "Overall PVE standard deviation does not match final Table 3. "
        "Do not use these regional results."
    )

sample_csv = OUTPUT_DIR / "Table4_Per_Subject_Regional_PVE.csv"
summary_csv = OUTPUT_DIR / "Table4_Regional_PVE_Summary.csv"

with open(sample_csv, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(sample_rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(sample_rows)

summary_rows = [
    {
        "Region": "All vertices",
        "Mean_PVE": all_mean,
        "Std_PVE": all_std,
        "Num_Subjects": EXPECTED_N
    },
    {
        "Region": "Front-facing",
        "Mean_PVE": front_mean,
        "Std_PVE": front_std,
        "Num_Subjects": EXPECTED_N
    },
    {
        "Region": "Back-facing",
        "Mean_PVE": back_mean,
        "Std_PVE": back_std,
        "Num_Subjects": EXPECTED_N
    }
]

with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Region",
            "Mean_PVE",
            "Std_PVE",
            "Num_Subjects"
        ]
    )
    writer.writeheader()
    writer.writerows(summary_rows)

summary_txt = OUTPUT_DIR / "Table4_Final_Results.txt"

with open(summary_txt, "w", encoding="utf-8") as f:
    f.write("TABLE 4 - REGIONAL PVE ANALYSIS\n")
    f.write(f"Independent subjects: {EXPECTED_N}\n\n")
    f.write(f"All vertices: {all_mean:.6f} ± {all_std:.6f}\n")
    f.write(f"Front-facing: {front_mean:.6f} ± {front_std:.6f}\n")
    f.write(f"Back-facing: {back_mean:.6f} ± {back_std:.6f}\n")
    f.write(
        f"Back-facing higher: {back_higher_count}/{EXPECTED_N} "
        f"({back_higher_percentage:.2f}%)\n"
    )

print("\nValidation PASSED.")
print("Saved files:")
print(sample_csv)
print(summary_csv)
print(summary_txt)
print("=" * 65)
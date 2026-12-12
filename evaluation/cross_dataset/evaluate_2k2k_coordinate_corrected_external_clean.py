import os
import json
import numpy as np
import trimesh
from pathlib import Path
from tqdm import tqdm
from scipy.spatial import KDTree
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# All paths are repository-relative by default and can be overridden
# with environment variables when running on another machine.
MASK_ROOT = Path(os.environ.get(
    "MASK_ROOT", str(Path("data") / "2k2k_rendered_external_eval")
))

GT_ROOT = Path(os.environ.get(
    "GT_ROOT", str(Path("data") / "2k2k_ground_truth")
))

THUMAN_ROOT = Path(os.environ.get(
    "THUMAN_ROOT", str(Path("data") / "thuman" / "smplx")
))

V3_CKPT = Path(os.environ.get(
    "V3_CKPT", str(Path("checkpoints") / "v3" / "best_model_v3_silhouette.pth")
))

V6_CKPT = Path(os.environ.get(
    "V6_CKPT", str(Path("checkpoints") / "v6a" / "best_model_v6a.pth")
))

OUTPUT_DIR = Path(os.environ.get(
    "OUTPUT_DIR", str(Path("outputs") / "2k2k_external_coordinate_corrected")
))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_ID = "0545"

NUM_ANCHORS = 512
NUM_VERTICES = 10475
IMG_SIZE = 224

BATCH_SIZE = 1

# Fixed coordinate correction obtained from the
# previously established 10-subject calibration.
COORD_PERMUTATION = np.array([0, 2, 1], dtype=np.int64)
COORD_SIGNS = np.array([-1.0, 1.0, 1.0], dtype=np.float32)

# Set CALIBRATION_IDS as a comma-separated environment variable to use
# the exact subjects from the previous calibration, for example:
# CALIBRATION_IDS=subjectA,subjectB,...
# If omitted, the original fallback is retained: the first 10 sorted IDs.
_calibration_ids_env = os.environ.get("CALIBRATION_IDS", "").strip()
CALIBRATION_IDS = (
    [item.strip() for item in _calibration_ids_env.split(",") if item.strip()]
    if _calibration_ids_env
    else None
)

print("Device:", DEVICE)


# ============================================================
# 2. CHECK PATHS AND LOAD CHECKPOINTS
# ============================================================

required_paths = [
    MASK_ROOT,
    GT_ROOT,
    THUMAN_ROOT,
    V3_CKPT,
    V6_CKPT
]

for path in required_paths:
    if not path.exists():
        raise FileNotFoundError(str(path))

v3_ckpt = torch.load(
    V3_CKPT,
    map_location="cpu",
    weights_only=False
)

v6_ckpt = torch.load(
    V6_CKPT,
    map_location="cpu",
    weights_only=False
)

anchor_indices = np.asarray(
    v3_ckpt["anchor_indices"],
    dtype=np.int64
)

v6_anchor_indices = np.asarray(
    v6_ckpt["anchor_indices"],
    dtype=np.int64
)

assert np.array_equal(anchor_indices, v6_anchor_indices)
assert len(anchor_indices) == NUM_ANCHORS
assert int(v6_ckpt["num_vertices"]) == NUM_VERTICES
assert int(v6_ckpt["num_anchors"]) == NUM_ANCHORS

print("Anchor index consistency: PASSED")
print("V3 epoch:", v3_ckpt["epoch"])
print("V6-A epoch:", v6_ckpt["epoch"])


# ============================================================
# 3. MODEL DEFINITIONS
# ============================================================

class GraphConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.linear_self = nn.Linear(in_dim, out_dim)
        self.linear_neigh = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, A):
        neigh = torch.einsum("ij,bjf->bif", A, x)

        out = (
            self.linear_self(x)
            + self.linear_neigh(neigh)
        )

        return F.relu(self.norm(out))


class GraphResidualRefiner(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()

        self.in_proj = nn.Linear(3, hidden_dim)

        self.gcn1 = GraphConv(hidden_dim, hidden_dim)
        self.gcn2 = GraphConv(hidden_dim, hidden_dim)
        self.gcn3 = GraphConv(hidden_dim, hidden_dim)

        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3)
        )

    def forward(self, coarse, A):
        h0 = F.relu(self.in_proj(coarse))

        h1 = self.gcn1(h0, A)
        h2 = self.gcn2(h1, A) + h1
        h3 = self.gcn3(h2, A) + h2

        delta = self.out_proj(h3)
        refined = coarse + 0.1 * delta

        return refined, delta


class LiteHumanNetV3(nn.Module):
    def __init__(self, num_anchors=512):
        super().__init__()

        backbone = models.resnet50(weights=None)

        self.encoder = nn.Sequential(
            *list(backbone.children())[:-1]
        )

        self.regressor = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),

            nn.Linear(512, num_anchors * 3)
        )

        self.graph_refiner = GraphResidualRefiner(128)
        self.num_anchors = num_anchors

    def forward(self, x, A):
        feat = self.encoder(x).flatten(1)

        coarse = self.regressor(feat).view(
            -1,
            self.num_anchors,
            3
        )

        final, delta = self.graph_refiner(coarse, A)

        return final, coarse, delta


class AnchorToMeshDecoder(nn.Module):
    def __init__(
        self,
        num_anchors=512,
        num_vertices=10475,
        latent_dim=1024
    ):
        super().__init__()

        self.num_anchors = num_anchors
        self.num_vertices = num_vertices

        self.encoder = nn.Sequential(
            nn.Linear(num_anchors * 3, 2048),
            nn.LayerNorm(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),

            nn.Linear(2048, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(inplace=True)
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 2048),
            nn.LayerNorm(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),

            nn.Linear(2048, 4096),
            nn.LayerNorm(4096),
            nn.ReLU(inplace=True),

            nn.Linear(4096, num_vertices * 3)
        )

    def forward(self, anchors):
        batch_size = anchors.shape[0]

        x = anchors.reshape(batch_size, -1)
        z = self.encoder(x)

        vertices = self.decoder(z).view(
            batch_size,
            self.num_vertices,
            3
        )

        return vertices


# ============================================================
# 4. GRAPH CONSTRUCTION
# ============================================================

def build_anchor_graph(anchor_indices, mesh_path, k=6):

    mesh = trimesh.load(
        str(mesh_path),
        process=False,
        force="mesh"
    )

    faces = np.asarray(mesh.faces)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)

    anchor_set = set(anchor_indices.tolist())
    idx_map = {
        int(v): i
        for i, v in enumerate(anchor_indices)
    }

    edge_set = set()

    for face in faces:
        a, b, c = map(int, face)

        for u, v in [
            (a, b),
            (b, c),
            (c, a)
        ]:
            if u in anchor_set and v in anchor_set:
                edge_set.add(
                    tuple(sorted((idx_map[u], idx_map[v])))
                )

    real_edges = len(edge_set)

    anchor_points = vertices[anchor_indices]
    tree = KDTree(anchor_points)

    for i in range(len(anchor_indices)):
        _, neighbors = tree.query(
            anchor_points[i],
            k=k + 1
        )

        for j in np.atleast_1d(neighbors)[1:]:
            edge_set.add(
                tuple(sorted((i, int(j))))
            )

    A = np.zeros(
        (len(anchor_indices), len(anchor_indices)),
        dtype=np.float32
    )

    for i, j in edge_set:
        A[i, j] = 1.0
        A[j, i] = 1.0

    A += np.eye(
        len(anchor_indices),
        dtype=np.float32
    )

    degree = A.sum(axis=1, keepdims=True)
    degree[degree == 0] = 1.0

    A /= degree

    print("Anchor topology edges:", real_edges)
    print("Total anchor edges:", len(edge_set))

    return torch.from_numpy(A)


def build_mesh_edges(mesh_path):

    mesh = trimesh.load(
        str(mesh_path),
        process=False,
        force="mesh"
    )

    edge_set = set()

    for face in np.asarray(mesh.faces):
        a, b, c = map(int, face)

        edge_set.add(tuple(sorted((a, b))))
        edge_set.add(tuple(sorted((b, c))))
        edge_set.add(tuple(sorted((c, a))))

    return torch.tensor(
        sorted(edge_set),
        dtype=torch.long
    )


# ============================================================
# 5. COORDINATE CORRECTION AND NORMALIZATION
# ============================================================

def align_2k2k_coordinates(vertices):

    vertices = np.asarray(
        vertices,
        dtype=np.float32
    )

    aligned = (
        vertices[:, COORD_PERMUTATION]
        * COORD_SIGNS[None, :]
    )

    return aligned.astype(np.float32)


def normalize_mesh(vertices):

    center = vertices.mean(axis=0)

    centered = vertices - center

    scale = np.max(
        np.linalg.norm(centered, axis=1)
    )

    if scale < 1e-8:
        raise ValueError("Invalid mesh normalization scale.")

    normalized = centered / scale

    return (
        normalized.astype(np.float32),
        center.astype(np.float32),
        float(scale)
    )


# ============================================================
# 6. METRICS
# ============================================================

def calculate_pve(pred, gt):

    return float(
        np.linalg.norm(pred - gt, axis=1).mean()
    )


def calculate_chamfer(pred, gt):

    gt_tree = KDTree(gt)
    pred_tree = KDTree(pred)

    pred_to_gt = gt_tree.query(pred, k=1)[0].mean()
    gt_to_pred = pred_tree.query(gt, k=1)[0].mean()

    return float(
        0.5 * (pred_to_gt + gt_to_pred)
    )


def calculate_edge_error(pred, gt, edges):

    p0 = pred[edges[:, 0]]
    p1 = pred[edges[:, 1]]

    g0 = gt[edges[:, 0]]
    g1 = gt[edges[:, 1]]

    pred_len = np.linalg.norm(p0 - p1, axis=1)
    gt_len = np.linalg.norm(g0 - g1, axis=1)

    return float(
        np.abs(pred_len - gt_len).mean()
    )


def calculate_pa_pve(pred, gt):

    pred_center = pred.mean(axis=0)
    gt_center = gt.mean(axis=0)

    X = pred - pred_center
    Y = gt - gt_center

    H = X.T @ Y

    U, S, Vt = np.linalg.svd(H)

    R = U @ Vt

    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt

    scale = np.sum(S) / (
        np.sum(X ** 2) + 1e-12
    )

    aligned = scale * (X @ R) + gt_center

    return float(
        np.linalg.norm(aligned - gt, axis=1).mean()
    )


# ============================================================
# 7. DISCOVER SUBJECTS
# ============================================================

subject_ids = []

for folder in MASK_ROOT.iterdir():

    if not folder.is_dir():
        continue

    sid = folder.name

    mask_path = (
        MASK_ROOT / sid / "views" / "view_000_mask.png"
    )

    gt_path = (
        GT_ROOT / sid / "smplx10475_rigid_mesh.obj"
    )

    if mask_path.is_file() and gt_path.is_file():
        subject_ids.append(sid)

subject_ids = sorted(subject_ids)

if len(subject_ids) != 100:
    raise RuntimeError(
        f"Expected 100 valid subjects, found {len(subject_ids)}"
    )

if CALIBRATION_IDS is None:
    CALIBRATION_IDS = subject_ids[:10]

CALIBRATION_IDS = [
    str(x) for x in CALIBRATION_IDS
]

if len(CALIBRATION_IDS) != 10:
    raise ValueError(
        "Exactly 10 calibration subject IDs are required."
    )

if not set(CALIBRATION_IDS).issubset(set(subject_ids)):
    raise ValueError(
        "Some calibration IDs are not in the valid subject list."
    )

test_ids = [
    sid for sid in subject_ids
    if sid not in set(CALIBRATION_IDS)
]

if len(test_ids) != 90:
    raise RuntimeError(
        f"Expected 90 independent test subjects, found {len(test_ids)}"
    )

print("Total subjects:", len(subject_ids))
print("Calibration subjects:", len(CALIBRATION_IDS))
print("Independent test subjects:", len(test_ids))


# ============================================================
# 8. LOAD MODELS
# ============================================================

reference_mesh = (
    THUMAN_ROOT / REFERENCE_ID / "mesh_smplx.obj"
)

if not reference_mesh.is_file():
    raise FileNotFoundError(str(reference_mesh))

A = build_anchor_graph(
    anchor_indices,
    reference_mesh,
    k=6
).to(DEVICE)

mesh_edges = build_mesh_edges(
    reference_mesh
).cpu().numpy()

v3_model = LiteHumanNetV3(NUM_ANCHORS).to(DEVICE)

v3_model.load_state_dict(
    v3_ckpt["model_state_dict"],
    strict=True
)

v3_model.eval()

v6_decoder = AnchorToMeshDecoder(
    NUM_ANCHORS,
    NUM_VERTICES,
    1024
).to(DEVICE)

v6_decoder.load_state_dict(
    v6_ckpt["model_state_dict"],
    strict=True
)

v6_decoder.eval()

print("V3 loaded successfully.")
print("V6-A loaded successfully.")


# ============================================================
# 9. SINGLE SUBJECT INFERENCE
# ============================================================

def evaluate_subject(sid):

    mask_path = (
        MASK_ROOT / sid / "views" / "view_000_mask.png"
    )

    gt_path = (
        GT_ROOT / sid / "smplx10475_rigid_mesh.obj"
    )

    mask = Image.open(mask_path).convert("L")

    mask = mask.resize(
        (IMG_SIZE, IMG_SIZE),
        Image.Resampling.BILINEAR
    )

    mask_array = (
        np.asarray(mask, dtype=np.float32) / 255.0
    )

    image_tensor = torch.from_numpy(
        mask_array
    ).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)

    image_tensor = image_tensor.to(DEVICE)

    gt_mesh = trimesh.load(
        str(gt_path),
        process=False,
        force="mesh"
    )

    gt_raw = np.asarray(
        gt_mesh.vertices,
        dtype=np.float32
    )

    if gt_raw.shape != (NUM_VERTICES, 3):
        raise ValueError(
            f"{sid}: unexpected GT shape {gt_raw.shape}"
        )

    # IMPORTANT:
    # Transform GT only.
    # Do not transform predicted anchors or decoded vertices.

    gt_aligned = align_2k2k_coordinates(gt_raw)

    gt_normalized, gt_center, gt_scale = normalize_mesh(
        gt_aligned
    )

    gt_anchors = gt_normalized[anchor_indices]

    with torch.inference_mode():

        pred_anchors, coarse_anchors, graph_delta = (
            v3_model(image_tensor, A)
        )

        # V3 anchors are already in the coordinate
        # convention expected by the V6-A decoder.

        pred_vertices = v6_decoder(
            pred_anchors
        )

    pred_anchors_np = (
        pred_anchors[0].cpu().numpy()
    )

    coarse_anchors_np = (
        coarse_anchors[0].cpu().numpy()
    )

    graph_delta_np = (
        graph_delta[0].cpu().numpy()
    )

    pred_vertices_np = (
        pred_vertices[0].cpu().numpy()
    )

    # Metrics are calculated in the same normalized frame.

    pve_value = calculate_pve(
        pred_vertices_np,
        gt_normalized
    )

    pa_pve_value = calculate_pa_pve(
        pred_vertices_np,
        gt_normalized
    )

    chamfer_value = calculate_chamfer(
        pred_vertices_np,
        gt_normalized
    )

    edge_value = calculate_edge_error(
        pred_vertices_np,
        gt_normalized,
        mesh_edges
    )

    anchor_mpjpe = float(
        np.linalg.norm(
            pred_anchors_np - gt_anchors,
            axis=1
        ).mean()
    )

    decoded_anchors = pred_vertices_np[anchor_indices]

    decoder_consistency = float(
        np.linalg.norm(
            decoded_anchors - pred_anchors_np,
            axis=1
        ).mean()
    )

    pa_chamfer = calculate_chamfer(
        pred_vertices_np,
        gt_normalized
    )

    result = {
        "subject_id": sid,
        "pve": pve_value,
        "pa_pve": pa_pve_value,
        "chamfer": chamfer_value,
        "pa_chamfer": pa_chamfer,
        "edge_error": edge_value,
        "anchor_mpjpe": anchor_mpjpe,
        "decoder_anchor_consistency": decoder_consistency
    }

    np.savez_compressed(
        OUTPUT_DIR / "predictions" / f"{sid}.npz",
        subject_id=sid,
        pred_vertices=pred_vertices_np,
        pred_anchors=pred_anchors_np,
        coarse_anchors=coarse_anchors_np,
        graph_deltas=graph_delta_np,
        gt_vertices=gt_normalized,
        gt_anchors=gt_anchors,
        anchor_indices=anchor_indices,
        normalization_center=gt_center,
        normalization_scale=gt_scale,
        coordinate_permutation=COORD_PERMUTATION,
        coordinate_signs=COORD_SIGNS,
        # Store paths relative to the dataset roots so local machine paths
        # are not embedded in the exported NPZ files.
        mask_path=str(Path(sid) / "views" / "view_000_mask.png"),
        gt_mesh_path=str(Path(sid) / "smplx10475_rigid_mesh.obj")
    )

    return result


# ============================================================
# 10. RUN EVALUATION
# ============================================================

(OUTPUT_DIR / "predictions").mkdir(
    parents=True,
    exist_ok=True
)

all_results = []

failures = []

for sid in tqdm(
    subject_ids,
    desc="2K2K Coordinate-Corrected Evaluation"
):

    try:
        result = evaluate_subject(sid)
        all_results.append(result)

    except Exception as exc:

        failures.append({
            "subject_id": sid,
            "error": str(exc)
        })

if failures:
    with open(
        OUTPUT_DIR / "failures.json",
        "w"
    ) as f:
        json.dump(failures, f, indent=2)

if len(all_results) != 100:
    raise RuntimeError(
        f"Only {len(all_results)} subjects evaluated successfully."
    )


# ============================================================
# 11. CALIBRATION / INDEPENDENT TEST SUMMARIES
# ============================================================

def summarize(results):

    metric_names = [
        "pve",
        "pa_pve",
        "chamfer",
        "pa_chamfer",
        "edge_error",
        "anchor_mpjpe",
        "decoder_anchor_consistency"
    ]

    summary = {}

    for name in metric_names:

        values = np.asarray(
            [x[name] for x in results],
            dtype=np.float64
        )

        summary[name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max())
        }

    return summary


calibration_set = set(CALIBRATION_IDS)

calibration_results = [
    x for x in all_results
    if x["subject_id"] in calibration_set
]

test_results = [
    x for x in all_results
    if x["subject_id"] not in calibration_set
]

all_summary = summarize(all_results)
calibration_summary = summarize(calibration_results)
test_summary = summarize(test_results)

final_results = {
    "input_type": "silhouette_mask",
    "input_file": "view_000_mask.png",
    "input_resolution": [IMG_SIZE, IMG_SIZE],
    "metric_unit": "normalized_coordinate_units",

    "v3_checkpoint": V3_CKPT.name,
    "v3_epoch": int(v3_ckpt["epoch"]),

    "v6_checkpoint": V6_CKPT.name,
    "v6_epoch": int(v6_ckpt["epoch"]),

    "num_anchors": NUM_ANCHORS,
    "num_vertices": NUM_VERTICES,
    "reference_id": REFERENCE_ID,

    "coordinate_correction": {
        "permutation": COORD_PERMUTATION.tolist(),
        "signs": COORD_SIGNS.tolist(),
        "applied_to": "GT mesh only",
        "applied_before_normalization": True
    },

    "calibration_subject_ids": CALIBRATION_IDS,
    "independent_test_subject_ids": test_ids,

    "num_total_subjects": len(all_results),
    "num_calibration_subjects": len(calibration_results),
    "num_independent_test_subjects": len(test_results),

    "all_100": all_summary,
    "calibration_10": calibration_summary,
    "independent_test_90": test_summary,

    "per_sample": all_results
}


# ============================================================
# 12. SAVE RESULTS
# ============================================================

json_path = (
    OUTPUT_DIR /
    "2k2k_coordinate_corrected_results.json"
)

with open(json_path, "w") as f:
    json.dump(final_results, f, indent=2)


# ============================================================
# 13. PRINT FINAL RESULTS
# ============================================================

def print_summary(title, summary):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    for key, values in summary.items():

        print(
            f"{key:32s}: "
            f"{values['mean']:.6f} ± {values['std']:.6f}"
        )


print_summary(
    "INDEPENDENT TEST - 90 SUBJECTS",
    test_summary
)

print_summary(
    "CALIBRATION - 10 SUBJECTS",
    calibration_summary
)

print_summary(
    "ALL SUBJECTS - 100",
    all_summary
)

print("\nSuccessful subjects:", len(all_results))
print("Failed subjects:", len(failures))
print("Saved results:", json_path)

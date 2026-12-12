import os
import json
import pickle
import numpy as np
import trimesh
from tqdm import tqdm
from scipy.spatial import KDTree
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Configure these paths through environment variables when running the script.
# Defaults are repository-relative and contain no machine-specific locations.
IMAGE_DIR = os.environ.get(
    "IMAGE_DIR", os.path.join("data", "silhouettes", "train")
)
PKL_DIR = os.environ.get(
    "PKL_DIR", os.path.join("data", "meshes", "smplx")
)
SPLIT_PATH = os.environ.get(
    "SPLIT_PATH", os.path.join("configs", "split_ids.json")
)

V3_CKPT = os.environ.get(
    "V3_CKPT", os.path.join("checkpoints", "best_model_v3_silhouette.pth")
)
V6_CKPT = os.environ.get(
    "V6_CKPT", os.path.join("checkpoints", "best_model_v6a.pth")
)

OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR", os.path.join("outputs", "final_end_to_end_v3_v6a_corrected")
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_ANCHORS = 512
NUM_VERTICES = 10475
IMG_SIZE = 224
BATCH_SIZE = 4

print("Device:", DEVICE)

required_paths = [IMAGE_DIR, PKL_DIR, SPLIT_PATH, V3_CKPT, V6_CKPT]

for path in required_paths:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required path not found: {path}")

v3_ckpt = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
v6_ckpt = torch.load(V6_CKPT, map_location="cpu", weights_only=False)

anchor_indices_np = np.asarray(v3_ckpt["anchor_indices"], dtype=np.int64)
v6_anchor_indices = np.asarray(v6_ckpt["anchor_indices"], dtype=np.int64)

assert len(anchor_indices_np) == NUM_ANCHORS
assert np.array_equal(anchor_indices_np, v6_anchor_indices)
assert int(v6_ckpt["num_vertices"]) == NUM_VERTICES
assert int(v6_ckpt["num_anchors"]) == NUM_ANCHORS
assert anchor_indices_np.min() >= 0
assert anchor_indices_np.max() < NUM_VERTICES

print("Anchor consistency: PASSED")
print("V3 epoch:", v3_ckpt.get("epoch"))
print("V6-A epoch:", v6_ckpt.get("epoch"))
print("Number of anchors:", len(anchor_indices_np))


class FinalMeshDataset(Dataset):
    def __init__(self, image_dir, pkl_dir, sample_ids):
        self.image_dir = image_dir
        self.pkl_dir = pkl_dir
        self.sample_ids = [
            str(x).zfill(4) if str(x).isdigit() else str(x)
            for x in sample_ids
        ]

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sid = self.sample_ids[idx]

        mask_path = os.path.join(
            self.image_dir, sid, "view_000_mask.png"
        )

        mesh_path = os.path.join(
            self.pkl_dir, sid, "mesh_smplx.obj"
        )

        if not os.path.isfile(mask_path):
            raise FileNotFoundError(mask_path)

        if not os.path.isfile(mesh_path):
            raise FileNotFoundError(mesh_path)

        mask = Image.open(mask_path).convert("L")
        mask = mask.resize(
            (IMG_SIZE, IMG_SIZE),
            Image.Resampling.BILINEAR
        )

        mask_array = np.asarray(mask, dtype=np.float32) / 255.0
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0).repeat(3, 1, 1)

        mesh = trimesh.load(
            mesh_path,
            process=False,
            force="mesh"
        )

        vertices = np.asarray(mesh.vertices, dtype=np.float32)

        if vertices.shape != (NUM_VERTICES, 3):
            raise ValueError(
                f"{sid}: unexpected GT mesh shape {vertices.shape}"
            )

        center = vertices.mean(axis=0)
        centered = vertices - center
        scale = np.max(np.linalg.norm(centered, axis=1))

        if scale < 1e-8:
            scale = 1.0

        vertices_norm = centered / scale

        return {
            "image": mask_tensor,
            "gt_vertices": torch.from_numpy(vertices_norm),
            "gt_anchors": torch.from_numpy(
                vertices_norm[anchor_indices_np]
            ),
            "sample_id": sid
        }


def build_anchor_graph(anchor_indices, sample_mesh_path, k=6):
    mesh = trimesh.load(
        sample_mesh_path,
        process=False,
        force="mesh"
    )

    faces = np.asarray(mesh.faces)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)

    anchor_set = set(anchor_indices.tolist())
    idx_map = {int(v): i for i, v in enumerate(anchor_indices)}

    edge_set = set()

    for face in faces:
        v1, v2, v3 = map(int, face)

        for a, b in [(v1, v2), (v2, v3), (v3, v1)]:
            if a in anchor_set and b in anchor_set:
                edge_set.add(tuple(sorted((idx_map[a], idx_map[b]))))

    real_edges = len(edge_set)

    anchor_points = vertices[anchor_indices]
    tree = KDTree(anchor_points)

    for i in range(len(anchor_indices)):
        _, nbrs = tree.query(anchor_points[i], k=k + 1)

        for j in np.atleast_1d(nbrs)[1:]:
            edge_set.add(tuple(sorted((i, int(j)))))

    edges = sorted(edge_set)

    A = np.zeros(
        (len(anchor_indices), len(anchor_indices)),
        dtype=np.float32
    )

    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0

    A = A + np.eye(len(anchor_indices), dtype=np.float32)
    degree = A.sum(axis=1, keepdims=True)
    degree[degree == 0] = 1.0
    A = A / degree

    print("Anchor graph mesh edges:", real_edges)
    print("Total anchor graph edges:", len(edges))

    return torch.from_numpy(A)


def build_mesh_edges(sample_mesh_path):
    mesh = trimesh.load(
        sample_mesh_path,
        process=False,
        force="mesh"
    )

    faces = np.asarray(mesh.faces)

    edge_set = set()

    for face in faces:
        a, b, c = map(int, face)
        edge_set.add(tuple(sorted((a, b))))
        edge_set.add(tuple(sorted((b, c))))
        edge_set.add(tuple(sorted((c, a))))

    edges = np.asarray(sorted(edge_set), dtype=np.int64)

    print("Full mesh edges:", len(edges))

    return torch.from_numpy(edges)


class GraphConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.linear_self = nn.Linear(in_dim, out_dim)
        self.linear_neigh = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, A):
        neigh = torch.einsum("ij,bjf->bif", A, x)
        out = self.linear_self(x) + self.linear_neigh(neigh)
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
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])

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

        self.graph_refiner = GraphResidualRefiner(hidden_dim=128)
        self.num_anchors = num_anchors

    def forward(self, x, A):
        feat = self.encoder(x).flatten(1)
        coarse = self.regressor(feat).view(
            -1, self.num_anchors, 3
        )

        final, delta = self.graph_refiner(coarse, A)

        return final, coarse, delta


class AnchorToMeshDecoder(nn.Module):
    def __init__(self, num_anchors=512, num_vertices=10475, latent_dim=1024):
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


def pve(pred, gt):
    return torch.norm(pred - gt, dim=-1).mean()


def edge_length_error(pred, gt, edges):
    p0 = pred[edges[:, 0]]
    p1 = pred[edges[:, 1]]
    g0 = gt[edges[:, 0]]
    g1 = gt[edges[:, 1]]

    pred_len = torch.norm(p0 - p1, dim=-1)
    gt_len = torch.norm(g0 - g1, dim=-1)

    return torch.abs(pred_len - gt_len).mean()


def chamfer_distance_cpu(pred, gt):
    pred_np = pred.detach().cpu().numpy()
    gt_np = gt.detach().cpu().numpy()

    gt_tree = KDTree(gt_np)
    pred_tree = KDTree(pred_np)

    pred_to_gt = gt_tree.query(pred_np, k=1)[0].mean()
    gt_to_pred = pred_tree.query(gt_np, k=1)[0].mean()

    return float(0.5 * (pred_to_gt + gt_to_pred))


with open(SPLIT_PATH, "r") as f:
    split = json.load(f)

test_ids = [
    str(x).zfill(4) if str(x).isdigit() else str(x)
    for x in split["test"]
]

if len(test_ids) == 0:
    raise ValueError("The test split is empty.")

if len(set(test_ids)) != len(test_ids):
    raise ValueError("Duplicate sample IDs found in test split.")

print("Test samples:", len(test_ids))

test_ds = FinalMeshDataset(
    IMAGE_DIR,
    PKL_DIR,
    test_ids
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
    drop_last=False
)

reference_mesh = os.path.join(
    PKL_DIR,
    "0545",
    "mesh_smplx.obj"
)

if not os.path.isfile(reference_mesh):
    raise FileNotFoundError(reference_mesh)

A = build_anchor_graph(
    anchor_indices_np,
    reference_mesh,
    k=6
).to(DEVICE)

mesh_edges = build_mesh_edges(reference_mesh).to(DEVICE)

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

print("V3 silhouette checkpoint loaded.")
print("V6-A checkpoint loaded.")

metrics = {
    "final_pve": [],
    "final_chamfer": [],
    "final_edge_error": [],
    "anchor_mpjpe": [],
    "decoder_anchor_consistency": []
}

per_sample_results = []

print("Running corrected silhouette End-to-End evaluation...")

with torch.inference_mode():
    for batch in tqdm(
        test_loader,
        desc="V3 Silhouette + V6-A Test"
    ):
        images = batch["image"].to(DEVICE)
        gt_vertices = batch["gt_vertices"].to(DEVICE)
        gt_anchors = batch["gt_anchors"].to(DEVICE)
        sample_ids = batch["sample_id"]

        pred_anchors, coarse, delta = v3_model(images, A)
        pred_vertices = v6_decoder(pred_anchors)

        for i in range(images.shape[0]):
            pred_v = pred_vertices[i]
            gt_v = gt_vertices[i]
            pred_a = pred_anchors[i]
            gt_a = gt_anchors[i]

            pve_value = pve(pred_v, gt_v).item()

            chamfer_value = chamfer_distance_cpu(
                pred_v,
                gt_v
            )

            edge_value = edge_length_error(
                pred_v,
                gt_v,
                mesh_edges
            ).item()

            anchor_value = torch.norm(
                pred_a - gt_a,
                dim=-1
            ).mean().item()

            decoded_anchors = pred_v[anchor_indices_np]

            consistency_value = torch.norm(
                decoded_anchors - pred_a,
                dim=-1
            ).mean().item()

            values = {
                "final_pve": pve_value,
                "final_chamfer": chamfer_value,
                "final_edge_error": edge_value,
                "anchor_mpjpe": anchor_value,
                "decoder_anchor_consistency": consistency_value
            }

            for key, value in values.items():
                metrics[key].append(float(value))

            per_sample_results.append({
                "sample_id": sample_ids[i],
                **values
            })


if len(per_sample_results) != len(test_ids):
    raise RuntimeError(
        f"Evaluated {len(per_sample_results)} samples, "
        f"but test split contains {len(test_ids)}."
    )

avg = {
    key: float(np.mean(values))
    for key, values in metrics.items()
}

std = {
    key: float(np.std(values))
    for key, values in metrics.items()
}

results = {
    "input_type": "silhouette_mask",
    "input_file": "view_000_mask.png",
    "input_resolution": [IMG_SIZE, IMG_SIZE],
    "normalization": "per_mesh_center_and_max_radius",
    "metric_unit": "normalized_coordinate_units",
    "v3_checkpoint": V3_CKPT,
    "v3_epoch": int(v3_ckpt["epoch"]),
    "v6_checkpoint": V6_CKPT,
    "v6_epoch": int(v6_ckpt["epoch"]),
    "num_anchors": NUM_ANCHORS,
    "num_vertices": NUM_VERTICES,
    "reference_id": "0545",
    "num_test_samples": len(test_ids),
    "avg": avg,
    "std": std,
    "per_sample": per_sample_results
}

json_path = os.path.join(
    OUTPUT_DIR,
    "final_test_results_v3_silhouette_plus_v6a_corrected.json"
)

pkl_path = os.path.join(
    OUTPUT_DIR,
    "final_test_results_v3_silhouette_plus_v6a_corrected.pkl"
)

with open(json_path, "w") as f:
    json.dump(results, f, indent=2)

with open(pkl_path, "wb") as f:
    pickle.dump(results, f)

print("\n" + "=" * 65)
print("CORRECTED END-TO-END RESULTS")
print("Silhouette -> 512 Anchors -> Graph Refinement -> 10475 Vertices")
print("=" * 65)

for key in metrics:
    print(
        f"{key:32s}: "
        f"{avg[key]:.6f} ± {std[key]:.6f}"
    )

print("\nNumber of evaluated samples:", len(per_sample_results))
print("\nSaved:")
print(json_path)
print(pkl_path)
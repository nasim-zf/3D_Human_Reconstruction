"""Train and evaluate the No-Graph V3 + fixed V6-A ablation.

All filesystem locations are configurable through environment variables.
Default paths are relative to the repository root.
"""

import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import trimesh
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import KDTree
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from tqdm.auto import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_DIR = Path(os.environ.get("IMAGE_DIR", "data/silhouettes/train"))
PKL_DIR = Path(os.environ.get("PKL_DIR", "data/meshes/smplx"))
SPLIT_PATH = Path(os.environ.get("SPLIT_PATH", "configs/split_ids.json"))

V3_CKPT = Path(os.environ.get(
    "V3_CKPT", "checkpoints/structural_v3_silhouette/best_model_v3_silhouette.pth"
))
V6_CKPT = Path(os.environ.get(
    "V6_CKPT", "checkpoints/structural_v6_anchor_to_mesh_decoder_retrained/best_model_v6a.pth"
))

OUTPUT_DIR = Path(os.environ.get(
    "OUTPUT_DIR", "outputs/structural_v3_no_graph_ablation"
))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = OUTPUT_DIR / "best_model_v3_no_graph.pth"

NUM_ANCHORS = 512
NUM_VERTICES = 10475
IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

print("Device:", DEVICE)

required_paths = [IMAGE_DIR, PKL_DIR, SPLIT_PATH, V3_CKPT, V6_CKPT]
for path in required_paths:
    if not path.exists():
        raise FileNotFoundError(f"Required path does not exist: {path}")


# ============================================================
# 2. LOAD CHECKPOINT METADATA AND VERIFY ANCHOR CONSISTENCY
# ============================================================

v3_reference = torch.load(
    V3_CKPT, map_location="cpu", weights_only=False
)
v6_checkpoint = torch.load(
    V6_CKPT, map_location="cpu", weights_only=False
)

anchor_indices = np.asarray(v3_reference["anchor_indices"], dtype=np.int64)
v6_anchor_indices = np.asarray(
    v6_checkpoint["anchor_indices"], dtype=np.int64
)

assert len(anchor_indices) == NUM_ANCHORS
assert np.array_equal(anchor_indices, v6_anchor_indices)
assert int(v6_checkpoint["num_vertices"]) == NUM_VERTICES
assert int(v6_checkpoint["num_anchors"]) == NUM_ANCHORS

SEED = int(v3_reference.get("seed", 42))
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Anchor consistency: PASSED")
print("Seed:", SEED)


# ============================================================
# 3. LOAD AND VALIDATE DATA SPLITS
# ============================================================

with SPLIT_PATH.open("r", encoding="utf-8") as f:
    split = json.load(f)


def normalize_ids(ids):
    return [str(x).zfill(4) if str(x).isdigit() else str(x) for x in ids]


for required_split in ("train", "val", "test"):
    if required_split not in split:
        raise KeyError(f"Missing '{required_split}' split in {SPLIT_PATH}")

train_ids = normalize_ids(split["train"])
val_ids = normalize_ids(split["val"])
test_ids = normalize_ids(split["test"])

assert len(set(train_ids)) == len(train_ids)
assert len(set(val_ids)) == len(val_ids)
assert len(set(test_ids)) == len(test_ids)
assert not set(train_ids).intersection(val_ids)
assert not set(train_ids).intersection(test_ids)
assert not set(val_ids).intersection(test_ids)

print("Train samples:", len(train_ids))
print("Validation samples:", len(val_ids))
print("Test samples:", len(test_ids))


# ============================================================
# 4. DATASET FOR SILHOUETTES AND ANCHOR TARGETS
# ============================================================

class SilhouetteAnchorDataset(Dataset):
    def __init__(self, sample_ids):
        self.sample_ids = sample_ids

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sid = self.sample_ids[idx]
        mask_path = IMAGE_DIR / sid / "view_000_mask.png"
        mesh_path = PKL_DIR / sid / "mesh_smplx.obj"

        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)

        with Image.open(mask_path) as image:
            mask = image.convert("L").resize(
                (IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR
            )
            mask_array = np.asarray(mask, dtype=np.float32) / 255.0

        image_tensor = torch.from_numpy(mask_array).unsqueeze(0).repeat(3, 1, 1)

        mesh = trimesh.load(mesh_path, process=False, force="mesh")
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        if vertices.shape != (NUM_VERTICES, 3):
            raise ValueError(f"{sid}: unexpected mesh shape {vertices.shape}")

        center = vertices.mean(axis=0)
        centered = vertices - center
        scale = np.max(np.linalg.norm(centered, axis=1))
        if scale < 1e-8:
            scale = 1.0

        vertices_norm = centered / scale
        anchors = vertices_norm[anchor_indices]

        return image_tensor, torch.from_numpy(anchors), sid


# ============================================================
# 5. BUILD ANCHOR GRAPH FOR GRAPH-BASED REGULARIZATION LOSSES
# ============================================================

reference_mesh_path = PKL_DIR / "0545" / "mesh_smplx.obj"
if not reference_mesh_path.is_file():
    raise FileNotFoundError(reference_mesh_path)

reference_mesh = trimesh.load(
    reference_mesh_path, process=False, force="mesh"
)
reference_vertices = np.asarray(reference_mesh.vertices, dtype=np.float32)
reference_faces = np.asarray(reference_mesh.faces)

assert reference_vertices.shape == (NUM_VERTICES, 3)
assert anchor_indices.max() < len(reference_vertices)


def build_anchor_graph(anchor_vertex_indices, vertices, faces, k=6):
    anchor_set = set(anchor_vertex_indices.tolist())
    idx_map = {int(vertex_id): i for i, vertex_id in enumerate(anchor_vertex_indices)}
    edge_set = set()

    for face in faces:
        a, b, c = map(int, face)
        for u, v in ((a, b), (b, c), (c, a)):
            if u in anchor_set and v in anchor_set:
                edge_set.add(tuple(sorted((idx_map[u], idx_map[v]))))

    topology_edges = len(edge_set)
    anchor_points = vertices[anchor_vertex_indices]
    tree = KDTree(anchor_points)

    for i in range(len(anchor_vertex_indices)):
        _, neighbors = tree.query(anchor_points[i], k=k + 1)
        for j in np.atleast_1d(neighbors)[1:]:
            edge_set.add(tuple(sorted((i, int(j)))))

    edges = np.asarray(sorted(edge_set), dtype=np.int64)
    adjacency = np.zeros((NUM_ANCHORS, NUM_ANCHORS), dtype=np.float32)

    for i, j in edges:
        adjacency[i, j] = 1.0
        adjacency[j, i] = 1.0

    adjacency += np.eye(NUM_ANCHORS, dtype=np.float32)
    degree = adjacency.sum(axis=1, keepdims=True)
    adjacency = adjacency / np.maximum(degree, 1.0)

    print("Anchor topology edges:", topology_edges)
    print("Total anchor graph edges:", len(edges))
    return torch.from_numpy(adjacency), torch.from_numpy(edges)


adjacency_tensor, edge_index_tensor = build_anchor_graph(
    anchor_indices, reference_vertices, reference_faces, k=6
)
adjacency_tensor = adjacency_tensor.to(DEVICE)
edge_index_tensor = edge_index_tensor.to(DEVICE)


# ============================================================
# 6. NO-GRAPH V3 MODEL
# ============================================================

class SilhouetteNoGraph(nn.Module):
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
            nn.Linear(512, num_anchors * 3),
        )
        self.num_anchors = num_anchors

    def forward(self, images):
        features = self.encoder(images).flatten(1)
        return self.regressor(features).view(-1, self.num_anchors, 3)


def calculate_anchor_losses(pred, target, adjacency, edges):
    l1_loss = F.l1_loss(pred, target)
    mse_loss = F.mse_loss(pred, target)
    distances = torch.cdist(pred, target, p=2)
    chamfer_loss = (
        distances.min(dim=2)[0].mean()
        + distances.min(dim=1)[0].mean()
    )

    pred_lap = torch.einsum("ij,bjc->bic", adjacency, pred) - pred
    target_lap = torch.einsum("ij,bjc->bic", adjacency, target) - target
    laplacian_loss = F.l1_loss(pred_lap, target_lap)

    pred_edges = pred[:, edges[:, 0]] - pred[:, edges[:, 1]]
    target_edges = target[:, edges[:, 0]] - target[:, edges[:, 1]]
    pred_lengths = torch.norm(pred_edges, dim=-1)
    target_lengths = torch.norm(target_edges, dim=-1)
    edge_loss = F.l1_loss(pred_lengths, target_lengths)

    total_loss = (
        l1_loss
        + 0.5 * mse_loss
        + 0.05 * chamfer_loss
        + 0.3 * laplacian_loss
        + 0.3 * edge_loss
    )
    return {
        "total": total_loss,
        "l1": l1_loss,
        "mse": mse_loss,
        "chamfer": chamfer_loss,
        "laplacian": laplacian_loss,
        "edge": edge_loss,
    }


def anchor_mpjpe(pred, target):
    return torch.norm(pred - target, dim=-1).mean()


# ============================================================
# 7. TRAIN THE NO-GRAPH V3 MODEL
# ============================================================

train_dataset = SilhouetteAnchorDataset(train_ids)
val_dataset = SilhouetteAnchorDataset(val_ids)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
    drop_last=False,
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
    drop_last=False,
)

model = SilhouetteNoGraph(num_anchors=NUM_ANCHORS).to(DEVICE)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-7
)

best_val_loss = float("inf")
history = []

print("\nStarting No-Graph training...")
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Model parameters:", sum(p.numel() for p in model.parameters()))

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss_sum = 0.0
    train_mpjpe_sum = 0.0
    train_count = 0

    train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} Train")
    for images, targets, _ in train_bar:
        images = images.to(DEVICE)
        targets = targets.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)

        predictions = model(images)
        losses = calculate_anchor_losses(
            predictions, targets, adjacency_tensor, edge_index_tensor
        )
        loss = losses["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = images.size(0)
        train_loss_sum += loss.item() * batch_size
        train_mpjpe_sum += (
            anchor_mpjpe(predictions.detach(), targets).item() * batch_size
        )
        train_count += batch_size
        train_bar.set_postfix(loss=f"{loss.item():.5f}")

    if train_count == 0:
        raise RuntimeError("Training split is empty; cannot train the model.")
    train_loss = train_loss_sum / train_count
    train_mpjpe = train_mpjpe_sum / train_count

    model.eval()
    val_loss_sum = 0.0
    val_mpjpe_sum = 0.0
    val_count = 0

    with torch.inference_mode():
        for images, targets, _ in tqdm(
            val_loader, desc=f"Epoch {epoch}/{EPOCHS} Validation"
        ):
            images = images.to(DEVICE)
            targets = targets.to(DEVICE)
            predictions = model(images)
            losses = calculate_anchor_losses(
                predictions, targets, adjacency_tensor, edge_index_tensor
            )
            batch_size = images.size(0)
            val_loss_sum += losses["total"].item() * batch_size
            val_mpjpe_sum += (
                anchor_mpjpe(predictions, targets).item() * batch_size
            )
            val_count += batch_size

    if val_count == 0:
        raise RuntimeError("Validation split is empty; cannot select a checkpoint.")
    val_loss = val_loss_sum / val_count
    val_mpjpe = val_mpjpe_sum / val_count
    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]["lr"]

    epoch_record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_mpjpe": train_mpjpe,
        "val_loss": val_loss,
        "val_mpjpe": val_mpjpe,
        "learning_rate": current_lr,
    }
    history.append(epoch_record)

    print("\n" + "=" * 65)
    print(f"No-Graph Epoch {epoch}/{EPOCHS}")
    print("=" * 65)
    print(f"Train Loss: {train_loss:.6f}")
    print(f"Train Anchor MPJPE: {train_mpjpe:.6f}")
    print(f"Validation Loss: {val_loss:.6f}")
    print(f"Validation Anchor MPJPE: {val_mpjpe:.6f}")
    print(f"Learning Rate: {current_lr:.8f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "val_mpjpe": val_mpjpe,
                "anchor_indices": anchor_indices,
                "num_anchors": NUM_ANCHORS,
                "num_vertices": NUM_VERTICES,
                "reference_id": "0545",
                "input_type": "silhouette",
                "architecture": "ResNet50_MLP_NoGraph",
                "loss_definition": "L1+0.5MSE+0.05Chamfer+0.3Laplacian+0.3Edge",
                "seed": SEED,
                "history": history,
            },
            CHECKPOINT_PATH,
        )
        print("Best No-Graph checkpoint saved.")

print("\nTraining completed.")
print("Best validation loss:", best_val_loss)
print("Checkpoint:", CHECKPOINT_PATH)

with (OUTPUT_DIR / "training_history.json").open("w", encoding="utf-8") as f:
    json.dump(history, f, indent=2)


# ============================================================
# 8. LOAD BEST NO-GRAPH CHECKPOINT AND FIXED V6-A DECODER
# ============================================================

best_checkpoint = torch.load(
    CHECKPOINT_PATH, map_location="cpu", weights_only=False
)
no_graph_model = SilhouetteNoGraph(num_anchors=NUM_ANCHORS).to(DEVICE)
no_graph_model.load_state_dict(best_checkpoint["model_state_dict"], strict=True)
no_graph_model.eval()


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
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 2048),
            nn.LayerNorm(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(2048, 4096),
            nn.LayerNorm(4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_vertices * 3),
        )

    def forward(self, anchors):
        batch_size = anchors.shape[0]
        x = anchors.reshape(batch_size, -1)
        z = self.encoder(x)
        return self.decoder(z).view(batch_size, self.num_vertices, 3)


decoder = AnchorToMeshDecoder(NUM_ANCHORS, NUM_VERTICES, 1024).to(DEVICE)
decoder.load_state_dict(v6_checkpoint["model_state_dict"], strict=True)
decoder.eval()

print("\nNo-Graph checkpoint loaded.")
print("Fixed V6-A decoder loaded.")
print("No-Graph best epoch:", best_checkpoint["epoch"])
print("V6-A epoch:", v6_checkpoint["epoch"])


# ============================================================
# 9. TEST DATASET AND EVALUATION METRICS
# ============================================================

class FinalMeshDataset(Dataset):
    def __init__(self, sample_ids):
        self.sample_ids = sample_ids

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sid = self.sample_ids[idx]
        mask_path = IMAGE_DIR / sid / "view_000_mask.png"
        mesh_path = PKL_DIR / sid / "mesh_smplx.obj"
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)

        with Image.open(mask_path) as image:
            mask = image.convert("L").resize(
                (IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR
            )
            mask_array = np.asarray(mask, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(mask_array).unsqueeze(0).repeat(3, 1, 1)

        mesh = trimesh.load(mesh_path, process=False, force="mesh")
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        if vertices.shape != (NUM_VERTICES, 3):
            raise ValueError(f"{sid}: unexpected mesh shape {vertices.shape}")

        center = vertices.mean(axis=0)
        centered = vertices - center
        scale = np.max(np.linalg.norm(centered, axis=1))
        if scale < 1e-8:
            scale = 1.0
        vertices_norm = centered / scale

        return {
            "image": image_tensor,
            "gt_vertices": torch.from_numpy(vertices_norm),
            "gt_anchors": torch.from_numpy(vertices_norm[anchor_indices]),
            "sample_id": sid,
        }


def build_full_mesh_edges(mesh_path):
    mesh = trimesh.load(mesh_path, process=False, force="mesh")
    edge_set = set()
    for face in np.asarray(mesh.faces):
        a, b, c = map(int, face)
        edge_set.add(tuple(sorted((a, b))))
        edge_set.add(tuple(sorted((b, c))))
        edge_set.add(tuple(sorted((c, a))))
    return torch.tensor(sorted(edge_set), dtype=torch.long)


def calculate_pve(pred, gt):
    return torch.norm(pred - gt, dim=-1).mean()


def calculate_edge_error(pred, gt, edges):
    pred_edges = pred[edges[:, 0]] - pred[edges[:, 1]]
    gt_edges = gt[edges[:, 0]] - gt[edges[:, 1]]
    pred_lengths = torch.norm(pred_edges, dim=-1)
    gt_lengths = torch.norm(gt_edges, dim=-1)
    return torch.abs(pred_lengths - gt_lengths).mean()


def calculate_chamfer_cpu(pred, gt):
    pred_np = pred.detach().cpu().numpy()
    gt_np = gt.detach().cpu().numpy()
    gt_tree = KDTree(gt_np)
    pred_tree = KDTree(pred_np)
    pred_to_gt = gt_tree.query(pred_np, k=1)[0].mean()
    gt_to_pred = pred_tree.query(gt_np, k=1)[0].mean()
    return float(0.5 * (pred_to_gt + gt_to_pred))


test_dataset = FinalMeshDataset(test_ids)
test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
    drop_last=False,
)
mesh_edges = build_full_mesh_edges(reference_mesh_path).to(DEVICE)

print("Full mesh edges:", len(mesh_edges))
print("Evaluating No-Graph on official test split...")

metric_values = {
    "final_pve": [],
    "final_chamfer": [],
    "final_edge_error": [],
    "anchor_mpjpe": [],
    "decoder_anchor_consistency": [],
}
per_sample_results = []

with torch.inference_mode():
    for batch in tqdm(test_loader, desc="No-Graph + Fixed V6-A Test"):
        images = batch["image"].to(DEVICE)
        gt_vertices = batch["gt_vertices"].to(DEVICE)
        gt_anchors = batch["gt_anchors"].to(DEVICE)
        sample_ids = batch["sample_id"]

        pred_anchors = no_graph_model(images)
        pred_vertices = decoder(pred_anchors)

        for i in range(images.shape[0]):
            pred_v = pred_vertices[i]
            gt_v = gt_vertices[i]
            pred_a = pred_anchors[i]
            gt_a = gt_anchors[i]

            pve_value = calculate_pve(pred_v, gt_v).item()
            chamfer_value = calculate_chamfer_cpu(pred_v, gt_v)
            edge_value = calculate_edge_error(pred_v, gt_v, mesh_edges).item()
            anchor_value = torch.norm(pred_a - gt_a, dim=-1).mean().item()
            decoded_anchors = pred_v[anchor_indices]
            consistency_value = torch.norm(
                decoded_anchors - pred_a, dim=-1
            ).mean().item()

            values = {
                "final_pve": pve_value,
                "final_chamfer": chamfer_value,
                "final_edge_error": edge_value,
                "anchor_mpjpe": anchor_value,
                "decoder_anchor_consistency": consistency_value,
            }
            for key, value in values.items():
                metric_values[key].append(float(value))
            per_sample_results.append({"sample_id": sample_ids[i], **values})

assert len(per_sample_results) == len(test_ids)

average = {key: float(np.mean(values)) for key, values in metric_values.items()}
std = {key: float(np.std(values)) for key, values in metric_values.items()}

evaluation_results = {
    "method": "No-Graph V3 + Fixed V6-A",
    "input_type": "silhouette_mask",
    "input_file": "view_000_mask.png",
    "input_resolution": [IMG_SIZE, IMG_SIZE],
    "normalization": "per_mesh_center_and_max_radius",
    "metric_unit": "normalized_coordinate_units",
    # Store portable filenames rather than machine-specific absolute paths.
    "no_graph_checkpoint": CHECKPOINT_PATH.name,
    "no_graph_epoch": int(best_checkpoint["epoch"]),
    "no_graph_val_loss": float(best_checkpoint["best_val_loss"]),
    "v6_checkpoint": V6_CKPT.name,
    "v6_epoch": int(v6_checkpoint["epoch"]),
    "num_anchors": NUM_ANCHORS,
    "num_vertices": NUM_VERTICES,
    "reference_id": "0545",
    "num_test_samples": len(test_ids),
    "avg": average,
    "std": std,
    "per_sample": per_sample_results,
}

json_path = OUTPUT_DIR / "no_graph_test_results.json"
pkl_path = OUTPUT_DIR / "no_graph_test_results.pkl"
with json_path.open("w", encoding="utf-8") as f:
    json.dump(evaluation_results, f, indent=2)
with pkl_path.open("wb") as f:
    pickle.dump(evaluation_results, f)

print("\n" + "=" * 70)
print("NO-GRAPH ABLATION: FINAL TEST RESULTS")
print("Silhouette -> 512 Anchors -> Fixed V6-A -> 10475 Vertices")
print("=" * 70)
for key in metric_values:
    print(f"{key:32s}: {average[key]:.6f} ± {std[key]:.6f}")

print("\nBest No-Graph epoch:", best_checkpoint["epoch"])
print("Number of test samples:", len(per_sample_results))
print("\nSaved:")
print(CHECKPOINT_PATH)
print(json_path)
print(pkl_path)

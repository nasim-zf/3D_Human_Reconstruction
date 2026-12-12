# ============================================================
# Direct Dense Regression Baseline
# Silhouette -> 10,475 SMPL-X vertices
# Clean, repository-ready version
# ============================================================

import os
import json
import random
import pickle
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from tqdm.auto import tqdm
from scipy.spatial import cKDTree

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50


# ============================================================
# 1. Configuration
# ============================================================

SEED = 42

# Override these paths with environment variables when necessary.
IMAGE_ROOT = Path(os.environ.get("IMAGE_ROOT", "data/silhouettes/train"))
MESH_ROOT = Path(os.environ.get("MESH_ROOT", "data/meshes/smplx"))
SPLIT_PATH = Path(os.environ.get("SPLIT_PATH", "configs/split_ids.json"))
ANCHOR_PATH = Path(os.environ.get("ANCHOR_PATH", "configs/anchor_indices_512.npy"))

REFERENCE_ID = "0545"
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "outputs/direct_dense_regression_baseline"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = OUTPUT_DIR / "best_direct_dense.pth"

IMAGE_SIZE = 224
NUM_ANCHORS = 512
NUM_VERTICES = 10475

BATCH_SIZE = 4
EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# 2. Reproducibility
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True


# ============================================================
# 3. Load split
# ============================================================

if not SPLIT_PATH.is_file():
    raise FileNotFoundError(f"Split file not found: {SPLIT_PATH}")

with open(SPLIT_PATH, "r", encoding="utf-8") as f:
    split_data = json.load(f)

required_split_keys = ("train", "val", "test")
if all(key in split_data for key in required_split_keys):
    train_ids = [str(x) for x in split_data["train"]]
    val_ids = [str(x) for x in split_data["val"]]
    test_ids = [str(x) for x in split_data["test"]]
else:
    raise KeyError(
        "Unexpected split_ids.json structure. "
        f"Available keys: {list(split_data.keys())}"
    )

if not train_ids or not val_ids or not test_ids:
    raise ValueError("Train, validation, and test splits must all be non-empty.")

print("Train:", len(train_ids))
print("Validation:", len(val_ids))
print("Test:", len(test_ids))


# ============================================================
# 4. Load anchor indices
# ============================================================

if not ANCHOR_PATH.is_file():
    raise FileNotFoundError(f"Anchor index file not found: {ANCHOR_PATH}")

anchor_indices = np.load(ANCHOR_PATH).astype(np.int64)
assert len(anchor_indices) == NUM_ANCHORS
assert len(np.unique(anchor_indices)) == NUM_ANCHORS
assert anchor_indices.min() >= 0
assert anchor_indices.max() < NUM_VERTICES

anchor_indices_tensor = torch.tensor(
    anchor_indices, dtype=torch.long, device=DEVICE
)


# ============================================================
# 5. Full mesh topology
# ============================================================

reference_mesh_path = MESH_ROOT / REFERENCE_ID / "mesh_smplx.obj"
if not reference_mesh_path.is_file():
    raise FileNotFoundError(f"Reference mesh not found: {reference_mesh_path}")

reference_mesh = trimesh.load(reference_mesh_path, process=False, force="mesh")
if len(reference_mesh.vertices) != NUM_VERTICES:
    raise ValueError(
        f"Expected {NUM_VERTICES} reference vertices, "
        f"found {len(reference_mesh.vertices)}."
    )

faces = np.asarray(reference_mesh.faces, dtype=np.int64)
undirected_edges = np.concatenate(
    [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
)
undirected_edges = np.sort(undirected_edges, axis=1)
undirected_edges = np.unique(undirected_edges, axis=0)

edge_index_np = np.concatenate(
    [undirected_edges, undirected_edges[:, ::-1]], axis=0
)
edge_index = torch.tensor(
    edge_index_np.T, dtype=torch.long, device=DEVICE
)
edge_u = torch.tensor(undirected_edges[:, 0], dtype=torch.long, device=DEVICE)
edge_v = torch.tensor(undirected_edges[:, 1], dtype=torch.long, device=DEVICE)

degree = torch.bincount(
    edge_index[0], minlength=NUM_VERTICES
).float().clamp_min(1.0)

print("Reference vertices:", len(reference_mesh.vertices))
print("Faces:", len(faces))
print("Undirected edges:", len(undirected_edges))
print("Directed edges:", edge_index.shape[1])


# ============================================================
# 6. Dataset
# ============================================================

class DirectDenseDataset(Dataset):
    def __init__(self, sample_ids):
        self.sample_ids = sample_ids

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sid = self.sample_ids[idx]
        image_path = IMAGE_ROOT / sid / "view_000_mask.png"
        mesh_path = MESH_ROOT / sid / "mesh_smplx.obj"

        if not image_path.exists():
            raise FileNotFoundError(image_path)
        if not mesh_path.exists():
            raise FileNotFoundError(mesh_path)

        image = Image.open(image_path).convert("L")
        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
        )
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).unsqueeze(0).repeat(3, 1, 1)

        mesh = trimesh.load(mesh_path, process=False, force="mesh")
        vertices = np.asarray(mesh.vertices, dtype=np.float32)

        if vertices.shape != (NUM_VERTICES, 3):
            raise ValueError(
                f"Unexpected mesh shape for {sid}: {vertices.shape}"
            )

        center = vertices.mean(axis=0)
        centered = vertices - center
        scale = np.linalg.norm(centered, axis=1).max()
        if scale <= 0:
            raise ValueError(f"Invalid mesh scale for {sid}")

        normalized = centered / scale
        vertices_tensor = torch.from_numpy(normalized.astype(np.float32))
        return image_tensor, vertices_tensor, sid


train_dataset = DirectDenseDataset(train_ids)
val_dataset = DirectDenseDataset(val_ids)
test_dataset = DirectDenseDataset(test_ids)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)
test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=NUM_WORKERS,
)


# ============================================================
# 7. Direct Dense Regression Model
# ============================================================

class DirectDenseRegression(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = resnet50(weights=None)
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
            nn.Linear(512, NUM_VERTICES * 3),
        )

    def forward(self, x):
        features = self.encoder(x)
        features = torch.flatten(features, 1)
        output = self.regressor(features)
        return output.view(-1, NUM_VERTICES, 3)


model = DirectDenseRegression().to(DEVICE)
total_parameters = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {total_parameters:,}")


# ============================================================
# 8. Geometric loss functions
# ============================================================

def vertex_l1_loss(pred, target):
    return F.l1_loss(pred, target)


def vertex_mse_loss(pred, target):
    return F.mse_loss(pred, target)


def sampled_chamfer_loss(pred, target):
    pred_sample = pred.index_select(1, anchor_indices_tensor)
    target_sample = target.index_select(1, anchor_indices_tensor)
    distances = torch.cdist(pred_sample, target_sample, p=2)
    loss = distances.min(dim=2)[0].mean() + distances.min(dim=1)[0].mean()
    return loss


def mesh_laplacian_loss(pred, target):
    pred_neighbor_sum = torch.zeros_like(pred)
    target_neighbor_sum = torch.zeros_like(target)
    src = edge_index[0]
    dst = edge_index[1]

    pred_neighbor_sum.index_add_(1, src, pred[:, dst])
    target_neighbor_sum.index_add_(1, src, target[:, dst])

    deg = degree.view(1, NUM_VERTICES, 1)
    pred_laplacian = pred_neighbor_sum / deg - pred
    target_laplacian = target_neighbor_sum / deg - target
    return F.l1_loss(pred_laplacian, target_laplacian)


def mesh_edge_loss(pred, target):
    pred_lengths = torch.norm(pred[:, edge_u] - pred[:, edge_v], dim=-1)
    target_lengths = torch.norm(target[:, edge_u] - target[:, edge_v], dim=-1)
    return F.l1_loss(pred_lengths, target_lengths)


def total_loss_function(pred, target):
    l1 = vertex_l1_loss(pred, target)
    mse = vertex_mse_loss(pred, target)
    chamfer = sampled_chamfer_loss(pred, target)
    laplacian = mesh_laplacian_loss(pred, target)
    edge = mesh_edge_loss(pred, target)

    total = l1 + 0.5 * mse + 0.05 * chamfer + 0.3 * laplacian + 0.3 * edge
    metrics = {
        "l1": l1.detach().item(),
        "mse": mse.detach().item(),
        "chamfer": chamfer.detach().item(),
        "laplacian": laplacian.detach().item(),
        "edge": edge.detach().item(),
    }
    return total, metrics


# ============================================================
# 9. PVE evaluation
# ============================================================

def batch_pve(pred, target):
    distances = torch.norm(pred - target, dim=-1)
    return distances.mean()


# ============================================================
# 10. Optimizer and scheduler
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=8
)

best_val_pve = float("inf")
best_epoch = -1
history = []


# ============================================================
# 11. Training and validation
# ============================================================

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_losses = []
    train_pves = []

    train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} - Train")
    for images, target_vertices, _ in train_bar:
        images = images.to(DEVICE, non_blocking=True)
        target_vertices = target_vertices.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        pred_vertices = model(images)
        loss, loss_metrics = total_loss_function(pred_vertices, target_vertices)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        pve = batch_pve(pred_vertices.detach(), target_vertices)
        train_losses.append(loss.item())
        train_pves.append(pve.item())
        train_bar.set_postfix(loss=f"{loss.item():.5f}", pve=f"{pve.item():.5f}")

    train_loss = float(np.mean(train_losses))
    train_pve = float(np.mean(train_pves))

    # Validation
    model.eval()
    val_losses = []
    val_pves = []
    with torch.no_grad():
        for images, target_vertices, _ in tqdm(
            val_loader, desc=f"Epoch {epoch}/{EPOCHS} - Validation"
        ):
            images = images.to(DEVICE)
            target_vertices = target_vertices.to(DEVICE)
            pred_vertices = model(images)
            loss, _ = total_loss_function(pred_vertices, target_vertices)
            pve = batch_pve(pred_vertices, target_vertices)
            val_losses.append(loss.item())
            val_pves.append(pve.item())

    val_loss = float(np.mean(val_losses))
    val_pve = float(np.mean(val_pves))
    scheduler.step(val_pve)
    current_lr = optimizer.param_groups[0]["lr"]

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_pve": train_pve,
        "val_loss": val_loss,
        "val_pve": val_pve,
        "learning_rate": current_lr,
    })

    print("\n" + "=" * 65)
    print(f"Direct Dense Epoch {epoch}/{EPOCHS}")
    print("=" * 65)
    print(f"Train Loss: {train_loss:.6f}")
    print(f"Train PVE:  {train_pve:.6f}")
    print(f"Val Loss:   {val_loss:.6f}")
    print(f"Val PVE:    {val_pve:.6f}")
    print(f"Learning Rate: {current_lr:.8f}")

    if val_pve < best_val_pve:
        best_val_pve = val_pve
        best_epoch = epoch
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_pve": best_val_pve,
            "val_loss": val_loss,
            "num_vertices": NUM_VERTICES,
            "reference_id": REFERENCE_ID,
            "anchor_indices": anchor_indices,
            "input_type": "silhouette",
            "image_size": IMAGE_SIZE,
            "seed": SEED,
        }, CHECKPOINT_PATH)
        print("Best checkpoint saved.")
    print()


# ============================================================
# 12. Save training history
# ============================================================

with open(OUTPUT_DIR / "training_history.json", "w", encoding="utf-8") as f:
    json.dump(history, f, indent=4)

print("\nTraining completed.")
print("Best epoch:", best_epoch)
print("Best validation PVE:", best_val_pve)
print("Checkpoint:", CHECKPOINT_PATH)


# ============================================================
# 13. Load best checkpoint
# ============================================================

if not CHECKPOINT_PATH.is_file():
    raise FileNotFoundError(
        f"Best checkpoint was not created: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH, map_location=DEVICE, weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print("Loaded best checkpoint epoch:", checkpoint["epoch"])


# ============================================================
# 14. Full test evaluation
# ============================================================

test_records = []
all_pve = []
all_chamfer = []
all_edge_error = []

print("\nRunning Direct Dense Test Evaluation...")
for images, target_vertices, sample_ids_batch in tqdm(
    test_loader, desc="Direct Dense Test"
):
    sid = str(sample_ids_batch[0])
    images = images.to(DEVICE)

    with torch.no_grad():
        pred = model(images).squeeze(0).cpu().numpy()
    target = target_vertices.squeeze(0).numpy()

    # PVE
    vertex_distances = np.linalg.norm(pred - target, axis=1)
    pve = float(vertex_distances.mean())

    # Full dense Chamfer distance
    target_tree = cKDTree(target)
    pred_tree = cKDTree(pred)
    pred_to_target = target_tree.query(pred, k=1)[0]
    target_to_pred = pred_tree.query(target, k=1)[0]
    chamfer = float(pred_to_target.mean() + target_to_pred.mean())

    # Full mesh edge error
    pred_edge_lengths = np.linalg.norm(
        pred[undirected_edges[:, 0]] - pred[undirected_edges[:, 1]], axis=1
    )
    target_edge_lengths = np.linalg.norm(
        target[undirected_edges[:, 0]] - target[undirected_edges[:, 1]], axis=1
    )
    edge_error = float(np.mean(np.abs(pred_edge_lengths - target_edge_lengths)))

    all_pve.append(pve)
    all_chamfer.append(chamfer)
    all_edge_error.append(edge_error)
    test_records.append({
        "sample_id": sid,
        "final_pve": pve,
        "final_chamfer": chamfer,
        "final_edge_error": edge_error,
    })


# ============================================================
# 15. Summary and save results
# ============================================================

if not test_records:
    raise RuntimeError("Test evaluation produced no records.")

summary = {
    "model": "Direct Dense Regression",
    "checkpoint_epoch": int(checkpoint["epoch"]),
    "test_samples": len(test_records),
    "num_vertices": NUM_VERTICES,
    "pve_mean": float(np.mean(all_pve)),
    "pve_std": float(np.std(all_pve, ddof=1)) if len(all_pve) > 1 else 0.0,
    "chamfer_mean": float(np.mean(all_chamfer)),
    "chamfer_std": float(np.std(all_chamfer, ddof=1)) if len(all_chamfer) > 1 else 0.0,
    "edge_error_mean": float(np.mean(all_edge_error)),
    "edge_error_std": float(np.std(all_edge_error, ddof=1)) if len(all_edge_error) > 1 else 0.0,
    "per_sample": test_records,
}

print("\n" + "=" * 75)
print("DIRECT DENSE REGRESSION - TEST RESULTS")
print("=" * 75)
print(f"PVE: {summary['pve_mean']:.6f} +/- {summary['pve_std']:.6f}")
print(f"Chamfer: {summary['chamfer_mean']:.6f} +/- {summary['chamfer_std']:.6f}")
print(f"Edge Error: {summary['edge_error_mean']:.6f} +/- {summary['edge_error_std']:.6f}")
print("Test samples:", summary["test_samples"])

json_path = OUTPUT_DIR / "direct_dense_test_results.json"
pkl_path = OUTPUT_DIR / "direct_dense_test_results.pkl"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)
with open(pkl_path, "wb") as f:
    pickle.dump(summary, f)

print("\nResults saved:")
print(json_path)
print(pkl_path)

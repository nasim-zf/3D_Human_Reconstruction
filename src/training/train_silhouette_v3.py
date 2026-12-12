import os
import json
import random
import numpy as np
import trimesh
from PIL import Image
from tqdm import tqdm
from scipy.spatial import cKDTree

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_DIR = os.environ.get("IMAGE_DIR", os.path.join("data", "silhouettes", "train"))
MESH_DIR = os.environ.get("MESH_DIR", os.path.join("data", "meshes", "smplx"))
ANCHOR_PATH = os.environ.get("ANCHOR_PATH", os.path.join("configs", "anchor_indices_512.npy"))
SPLIT_PATH = os.environ.get("SPLIT_PATH", os.path.join("configs", "split_ids.json"))
REFERENCE_ID = "0545"

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", os.path.join("outputs", "structural_v3_silhouette"))
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_ANCHORS = 512
IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
KNN_K = 6

anchor_indices = np.load(ANCHOR_PATH).astype(np.int64)

with open(SPLIT_PATH, "r") as f:
    split_data = json.load(f)

def get_split_ids(data, names):
    for name in names:
        if name in data:
            return [str(x) for x in data[name]]
    raise KeyError(f"Split key not found. Available keys: {list(data.keys())}")

train_ids = get_split_ids(split_data, ["train_ids", "train"])
val_ids = get_split_ids(split_data, ["val_ids", "val", "valid_ids", "validation"])
test_ids = get_split_ids(split_data, ["test_ids", "test"])

print("Device:", DEVICE)
print("Train:", len(train_ids))
print("Validation:", len(val_ids))
print("Test:", len(test_ids))
print("Anchors:", len(anchor_indices))

class SilhouetteAnchorDataset(Dataset):
    def __init__(self, subject_ids):
        self.subject_ids = subject_ids
        self.valid_ids = []

        for sid in subject_ids:
            mask_path = os.path.join(IMAGE_DIR, sid, "view_000_mask.png")
            mesh_path = os.path.join(MESH_DIR, sid, "mesh_smplx.obj")

            if os.path.isfile(mask_path) and os.path.isfile(mesh_path):
                self.valid_ids.append(sid)

        if len(self.valid_ids) == 0:
            raise RuntimeError("No valid samples found. Check IMAGE_DIR and MESH_DIR.")

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, index):
        sid = self.valid_ids[index]

        mask_path = os.path.join(IMAGE_DIR, sid, "view_000_mask.png")
        mesh_path = os.path.join(MESH_DIR, sid, "mesh_smplx.obj")

        mask = Image.open(mask_path).convert("L")
        mask = mask.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)

        mask_array = np.asarray(mask, dtype=np.float32) / 255.0
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        mask_tensor = mask_tensor.repeat(3, 1, 1)

        mesh = trimesh.load(mesh_path, process=False, force="mesh")
        vertices = np.asarray(mesh.vertices, dtype=np.float32)

        if vertices.shape[0] <= int(anchor_indices.max()):
            raise RuntimeError(f"Invalid vertex count for subject {sid}: {vertices.shape[0]}")

        center = vertices.mean(axis=0)
        centered = vertices - center
        scale = np.linalg.norm(centered, axis=1).max()

        if scale < 1e-8:
            raise RuntimeError(f"Invalid mesh scale for subject {sid}")

        normalized_vertices = centered / scale
        anchors = normalized_vertices[anchor_indices]

        return (
            mask_tensor.float(),
            torch.from_numpy(anchors.astype(np.float32)),
            sid
        )

train_dataset = SilhouetteAnchorDataset(train_ids)
val_dataset = SilhouetteAnchorDataset(val_ids)

print("Valid train samples:", len(train_dataset))
print("Valid validation samples:", len(val_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=False
)

reference_mesh_path = os.path.join(
    MESH_DIR, REFERENCE_ID, "mesh_smplx.obj"
)

reference_mesh = trimesh.load(
    reference_mesh_path,
    process=False,
    force="mesh"
)

reference_vertices = np.asarray(reference_mesh.vertices, dtype=np.float32)
reference_faces = np.asarray(reference_mesh.faces, dtype=np.int64)
reference_anchors = reference_vertices[anchor_indices]

global_to_local = {
    int(global_idx): local_idx
    for local_idx, global_idx in enumerate(anchor_indices)
}

topology_edges = set()

for face in reference_faces:
    for a, b in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])]:
        if int(a) in global_to_local and int(b) in global_to_local:
            i = global_to_local[int(a)]
            j = global_to_local[int(b)]
            if i != j:
                topology_edges.add((min(i, j), max(i, j)))

tree = cKDTree(reference_anchors)
_, knn_indices = tree.query(reference_anchors, k=KNN_K + 1)

graph_edges = set(topology_edges)

for i in range(NUM_ANCHORS):
    for j in knn_indices[i, 1:]:
        j = int(j)
        if i != j:
            graph_edges.add((min(i, j), max(i, j)))

adjacency = np.zeros((NUM_ANCHORS, NUM_ANCHORS), dtype=np.float32)

for i, j in graph_edges:
    adjacency[i, j] = 1.0
    adjacency[j, i] = 1.0

np.fill_diagonal(adjacency, 1.0)

degree = adjacency.sum(axis=1, keepdims=True)
adjacency = adjacency / np.maximum(degree, 1.0)

edge_index = np.asarray(sorted(graph_edges), dtype=np.int64)

adjacency_tensor = torch.tensor(
    adjacency,
    dtype=torch.float32,
    device=DEVICE
)

edge_index_tensor = torch.tensor(
    edge_index,
    dtype=torch.long,
    device=DEVICE
)

print("Reference topology edges:", len(topology_edges))
print("Total graph edges:", len(graph_edges))
print("Average graph degree:", float(adjacency.sum(axis=1).mean()))

class GraphConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear_self = nn.Linear(in_channels, out_channels)
        self.linear_neigh = nn.Linear(in_channels, out_channels)
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x, adjacency):
        neigh = torch.einsum("ij,bjc->bic", adjacency, x)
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

    def forward(self, anchors, adjacency):
        h0 = F.relu(self.in_proj(anchors))
        h1 = self.gcn1(h0, adjacency)
        h2 = self.gcn2(h1, adjacency) + h1
        h3 = self.gcn3(h2, adjacency) + h2
        delta = self.out_proj(h3)
        refined = anchors + 0.1 * delta
        return refined, delta

class SilhouetteV3(nn.Module):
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
            nn.Linear(512, NUM_ANCHORS * 3)
        )

        self.graph_refiner = GraphResidualRefiner(128)

    def forward(self, image, adjacency):
        feature = self.encoder(image).flatten(1)
        coarse = self.regressor(feature).view(-1, NUM_ANCHORS, 3)
        refined, delta = self.graph_refiner(coarse, adjacency)
        return refined, coarse, delta

model = SilhouetteV3().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=6
)

def calculate_losses(pred, target, adjacency, edge_index):
    l1 = F.l1_loss(pred, target)
    mse = F.mse_loss(pred, target)

    distances = torch.cdist(pred, target, p=2)
    chamfer = distances.min(dim=2)[0].mean() + distances.min(dim=1)[0].mean()

    pred_lap = torch.einsum("ij,bjc->bic", adjacency, pred) - pred
    target_lap = torch.einsum("ij,bjc->bic", adjacency, target) - target
    lap = F.l1_loss(pred_lap, target_lap)

    pred_edges = pred[:, edge_index[:, 0]] - pred[:, edge_index[:, 1]]
    target_edges = target[:, edge_index[:, 0]] - target[:, edge_index[:, 1]]

    pred_lengths = torch.norm(pred_edges, dim=-1)
    target_lengths = torch.norm(target_edges, dim=-1)
    edge = F.l1_loss(pred_lengths, target_lengths)

    total = l1 + 0.5 * mse + 0.05 * chamfer + 0.3 * lap + 0.3 * edge

    return total, l1, chamfer, lap, edge

def run_epoch(loader, training):
    model.train(training)

    total_losses = []
    mpjpe_values = []
    l1_values = []
    chamfer_values = []
    lap_values = []
    edge_values = []

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        progress = tqdm(loader, leave=False)

        for images, targets, _ in progress:
            images = images.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            predictions, coarse, delta = model(images, adjacency_tensor)

            loss, l1, chamfer, lap, edge = calculate_losses(
                predictions,
                targets,
                adjacency_tensor,
                edge_index_tensor
            )

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            per_sample_mpjpe = torch.norm(
                predictions - targets,
                dim=-1
            ).mean(dim=1)

            total_losses.append(loss.item())
            mpjpe_values.extend(per_sample_mpjpe.detach().cpu().numpy().tolist())
            l1_values.append(l1.item())
            chamfer_values.append(chamfer.item())
            lap_values.append(lap.item())
            edge_values.append(edge.item())

            progress.set_postfix(
                loss=f"{loss.item():.5f}",
                mpjpe=f"{per_sample_mpjpe.mean().item():.5f}"
            )

    return {
        "loss": float(np.mean(total_losses)),
        "mpjpe": float(np.mean(mpjpe_values)),
        "mpjpe_std": float(np.std(mpjpe_values)),
        "l1": float(np.mean(l1_values)),
        "chamfer": float(np.mean(chamfer_values)),
        "lap": float(np.mean(lap_values)),
        "edge": float(np.mean(edge_values))
    }

best_val_loss = float("inf")
history = []

for epoch in range(1, EPOCHS + 1):
    train_metrics = run_epoch(train_loader, True)
    val_metrics = run_epoch(val_loader, False)

    scheduler.step(val_metrics["loss"])

    current_lr = optimizer.param_groups[0]["lr"]

    record = {
        "epoch": epoch,
        "train": train_metrics,
        "validation": val_metrics,
        "learning_rate": current_lr
    }

    history.append(record)

    print(
        f"Epoch {epoch:03d}/{EPOCHS} | "
        f"Train Loss: {train_metrics['loss']:.6f} | "
        f"Val Loss: {val_metrics['loss']:.6f} | "
        f"Val MPJPE: {val_metrics['mpjpe']:.6f} | "
        f"LR: {current_lr:.2e}"
    )

    if val_metrics["loss"] < best_val_loss:
        best_val_loss = val_metrics["loss"]

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "val_metrics": val_metrics,
                "anchor_indices": anchor_indices,
                "image_size": IMAGE_SIZE,
                "input_type": "grayscale_silhouette",
                "normalization": "divide_by_255",
                "seed": SEED
            },
            os.path.join(OUTPUT_DIR, "best_model_v3_silhouette.pth")
        )

        print("Best silhouette checkpoint saved.")

    with open(os.path.join(OUTPUT_DIR, "history_v3_silhouette.json"), "w") as f:
        json.dump(history, f, indent=2)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "epoch": EPOCHS,
        "history": history
    },
    os.path.join(OUTPUT_DIR, "last_model_v3_silhouette.pth")
)

print("Training completed.")
print("Best validation loss:", best_val_loss)
print("Output directory:", OUTPUT_DIR)
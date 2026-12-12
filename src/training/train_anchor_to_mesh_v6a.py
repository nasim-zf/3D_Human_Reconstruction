import os
import json
import random

import numpy as np
import trimesh
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Configure these paths through environment variables when needed.
PKL_DIR = os.environ.get("PKL_DIR", os.path.join("data", "meshes", "smplx"))
ANCHOR_PATH = os.environ.get("ANCHOR_PATH", os.path.join("configs", "anchor_indices_512.npy"))
SPLIT_PATH = os.environ.get("SPLIT_PATH", os.path.join("configs", "split_ids.json"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", os.path.join("outputs", "structural_v6_anchor_to_mesh_decoder_retrained"))
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_ANCHORS = 512
NUM_VERTICES = 10475

BATCH_SIZE = 8
EPOCHS = 120
LR = 1e-4
WEIGHT_DECAY = 1e-4

LAMBDA_VERTEX = 1.0
LAMBDA_ANCHOR = 2.0
LAMBDA_EDGE = 0.1

NUM_WORKERS = 0

print("Device:", DEVICE)
print("Output:", OUTPUT_DIR)

if not os.path.isfile(ANCHOR_PATH):
    raise FileNotFoundError(ANCHOR_PATH)

if not os.path.isfile(SPLIT_PATH):
    raise FileNotFoundError(SPLIT_PATH)

if not os.path.isdir(PKL_DIR):
    raise FileNotFoundError(PKL_DIR)

anchor_indices_np = np.load(ANCHOR_PATH).astype(np.int64)

assert len(anchor_indices_np) == NUM_ANCHORS
assert len(np.unique(anchor_indices_np)) == NUM_ANCHORS
assert anchor_indices_np.min() >= 0
assert anchor_indices_np.max() < NUM_VERTICES

anchor_indices = torch.tensor(
    anchor_indices_np,
    dtype=torch.long,
    device=DEVICE
)

with open(SPLIT_PATH, "r") as f:
    split = json.load(f)

train_ids = [str(x) for x in split["train"]]
val_ids = [str(x) for x in split["val"]]
test_ids = [str(x) for x in split["test"]]

print("Train:", len(train_ids))
print("Validation:", len(val_ids))
print("Test:", len(test_ids))
print("Anchor index validation: PASSED")


class AnchorToMeshDataset(Dataset):
    def __init__(self, pkl_dir, anchor_indices, sample_ids):
        self.pkl_dir = pkl_dir
        self.anchor_indices = anchor_indices
        self.sample_ids = sample_ids

        self.valid_ids = []

        for sid in self.sample_ids:
            mesh_path = os.path.join(
                self.pkl_dir,
                sid,
                "mesh_smplx.obj"
            )

            if not os.path.isfile(mesh_path):
                raise FileNotFoundError(mesh_path)

            self.valid_ids.append(sid)

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        sid = self.valid_ids[idx]

        mesh_path = os.path.join(
            self.pkl_dir,
            sid,
            "mesh_smplx.obj"
        )

        mesh = trimesh.load(
            mesh_path,
            process=False,
            force="mesh"
        )

        vertices = np.asarray(
            mesh.vertices,
            dtype=np.float32
        )

        if vertices.shape[0] != NUM_VERTICES:
            raise RuntimeError(
                f"Subject {sid}: expected {NUM_VERTICES} vertices, "
                f"found {vertices.shape[0]}"
            )

        center = vertices.mean(axis=0)
        centered = vertices - center

        scale = np.max(
            np.linalg.norm(centered, axis=1)
        )

        if scale < 1e-8:
            raise RuntimeError(
                f"Invalid mesh scale for subject {sid}"
            )

        vertices_norm = centered / scale
        anchors = vertices_norm[self.anchor_indices]

        return {
            "anchors": torch.from_numpy(
                anchors.astype(np.float32)
            ),
            "vertices": torch.from_numpy(
                vertices_norm.astype(np.float32)
            ),
            "sample_id": sid
        }


train_ds = AnchorToMeshDataset(
    PKL_DIR,
    anchor_indices_np,
    train_ids
)

val_ds = AnchorToMeshDataset(
    PKL_DIR,
    anchor_indices_np,
    val_ids
)

print("Train dataset:", len(train_ds))
print("Validation dataset:", len(val_ds))

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    drop_last=True,
    pin_memory=True
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    drop_last=False,
    pin_memory=True
)


REFERENCE_ID = "0545"

reference_mesh_path = os.path.join(
    PKL_DIR,
    REFERENCE_ID,
    "mesh_smplx.obj"
)

if not os.path.isfile(reference_mesh_path):
    raise FileNotFoundError(reference_mesh_path)

reference_mesh = trimesh.load(
    reference_mesh_path,
    process=False,
    force="mesh"
)

reference_vertices = np.asarray(
    reference_mesh.vertices
)

reference_faces = np.asarray(
    reference_mesh.faces
)

if reference_vertices.shape[0] != NUM_VERTICES:
    raise RuntimeError(
        f"Reference mesh has {reference_vertices.shape[0]} vertices"
    )

edge_set = set()

for face in reference_faces:
    a, b, c = map(int, face)

    edge_set.add(tuple(sorted((a, b))))
    edge_set.add(tuple(sorted((b, c))))
    edge_set.add(tuple(sorted((c, a))))

mesh_edges_np = np.asarray(
    sorted(edge_set),
    dtype=np.int64
)

if mesh_edges_np.min() < 0 or mesh_edges_np.max() >= NUM_VERTICES:
    raise RuntimeError("Invalid mesh edge indices")

mesh_edges = torch.tensor(
    mesh_edges_np,
    dtype=torch.long,
    device=DEVICE
)

print("Reference ID:", REFERENCE_ID)
print("Reference vertices:", len(reference_vertices))
print("Reference faces:", len(reference_faces))
print("Full mesh edges:", len(mesh_edges_np))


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


def pve_per_sample(pred, gt):
    return torch.norm(
        pred - gt,
        dim=-1
    ).mean(dim=1)


def anchor_consistency_loss(
    pred_vertices,
    gt_anchors,
    anchor_indices
):
    pred_anchors = pred_vertices[:, anchor_indices, :]

    return F.l1_loss(
        pred_anchors,
        gt_anchors
    )


def edge_length_loss(pred, gt, edges):
    p0 = pred[:, edges[:, 0], :]
    p1 = pred[:, edges[:, 1], :]

    g0 = gt[:, edges[:, 0], :]
    g1 = gt[:, edges[:, 1], :]

    pred_len = torch.norm(p0 - p1, dim=-1)
    gt_len = torch.norm(g0 - g1, dim=-1)

    return F.l1_loss(
        pred_len,
        gt_len
    )


def total_loss(
    pred_vertices,
    gt_vertices,
    gt_anchors,
    anchor_indices,
    edges
):
    lv = F.l1_loss(
        pred_vertices,
        gt_vertices
    )

    la = anchor_consistency_loss(
        pred_vertices,
        gt_anchors,
        anchor_indices
    )

    le = edge_length_loss(
        pred_vertices,
        gt_vertices,
        edges
    )

    loss = (
        LAMBDA_VERTEX * lv +
        LAMBDA_ANCHOR * la +
        LAMBDA_EDGE * le
    )

    return loss, {
        "vertex_l1": lv.detach().item(),
        "anchor_l1": la.detach().item(),
        "edge": le.detach().item()
    }


model = AnchorToMeshDecoder(
    num_anchors=NUM_ANCHORS,
    num_vertices=NUM_VERTICES,
    latent_dim=1024
).to(DEVICE)

params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Trainable parameters:", f"{params:,}")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=10
)


best_val_pve = float("inf")
history = []


for epoch in range(1, EPOCHS + 1):

    print("\n" + "=" * 70)
    print(f"V6-A Anchor-to-Mesh Epoch {epoch}/{EPOCHS}")
    print("=" * 70)

    model.train()

    train_losses = []
    train_pves = []

    for batch in tqdm(train_loader, desc="Train"):

        anchors = batch["anchors"].to(
            DEVICE,
            non_blocking=True
        )

        vertices = batch["vertices"].to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        pred_vertices = model(anchors)

        loss, loss_dict = total_loss(
            pred_vertices,
            vertices,
            anchors,
            anchor_indices,
            mesh_edges
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        train_losses.append(loss.item())

        per_sample_pve = pve_per_sample(
            pred_vertices.detach(),
            vertices
        )

        train_pves.extend(
            per_sample_pve.cpu().numpy().tolist()
        )

    model.eval()

    val_losses = []
    val_pves = []

    with torch.no_grad():

        for batch in tqdm(val_loader, desc="Validation"):

            anchors = batch["anchors"].to(
                DEVICE,
                non_blocking=True
            )

            vertices = batch["vertices"].to(
                DEVICE,
                non_blocking=True
            )

            pred_vertices = model(anchors)

            loss, loss_dict = total_loss(
                pred_vertices,
                vertices,
                anchors,
                anchor_indices,
                mesh_edges
            )

            val_losses.append(loss.item())

            per_sample_pve = pve_per_sample(
                pred_vertices,
                vertices
            )

            val_pves.extend(
                per_sample_pve.cpu().numpy().tolist()
            )

    train_loss = float(np.mean(train_losses))
    train_pve = float(np.mean(train_pves))

    val_loss = float(np.mean(val_losses))
    val_pve = float(np.mean(val_pves))
    val_pve_std = float(np.std(val_pves))

    scheduler.step(val_pve)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Train Loss: {train_loss:.6f} | "
        f"Train PVE: {train_pve:.6f}"
    )

    print(
        f"Val Loss: {val_loss:.6f} | "
        f"Val PVE: {val_pve:.6f} | "
        f"Val PVE Std: {val_pve_std:.6f}"
    )

    print(f"Learning Rate: {current_lr:.8f}")

    record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_pve": train_pve,
        "val_loss": val_loss,
        "val_pve": val_pve,
        "val_pve_std": val_pve_std,
        "lr": current_lr
    }

    history.append(record)

    history_path = os.path.join(
        OUTPUT_DIR,
        "history_v6_anchor_to_mesh.json"
    )

    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    if val_pve < best_val_pve:

        best_val_pve = val_pve

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_pve": val_pve,
                "val_pve_std": val_pve_std,
                "best_val_pve": best_val_pve,
                "model": "V6A_AnchorToMeshDecoder",
                "num_anchors": NUM_ANCHORS,
                "num_vertices": NUM_VERTICES,
                "anchor_indices": anchor_indices_np,
                "reference_id": REFERENCE_ID,
                "seed": SEED
            },
            os.path.join(
                OUTPUT_DIR,
                "best_model_v6a.pth"
            )
        )

        print(
            f"Saved best V6-A | "
            f"Epoch: {epoch} | "
            f"Val PVE: {val_pve:.6f}"
        )

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_pve": val_pve,
            "best_val_pve": best_val_pve,
            "model": "V6A_AnchorToMeshDecoder",
            "num_anchors": NUM_ANCHORS,
            "num_vertices": NUM_VERTICES,
            "anchor_indices": anchor_indices_np,
            "reference_id": REFERENCE_ID,
            "seed": SEED
        },
        os.path.join(
            OUTPUT_DIR,
            "last_model_v6a.pth"
        )
    )

    print("Checkpoint and history saved.")


print("\nV6-A training finished.")
print("Best Validation PVE:", best_val_pve)
print("Output directory:", OUTPUT_DIR)
print(
    "Best checkpoint:",
    os.path.join(OUTPUT_DIR, "best_model_v6a.pth")
)

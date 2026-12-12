import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import trimesh

from PIL import Image
from scipy.spatial import cKDTree
from tqdm.auto import tqdm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS
# ============================================================

# All paths are relative by default and can be overridden with environment variables.
# Expected repository layout:
#   checkpoints/                  model checkpoint files
#   configs/split_ids.json        train/validation/test split definition
#   data/silhouettes/train/       <subject_id>/view_000_mask.png
#   data/meshes/smplx/            <subject_id>/mesh_smplx.obj
#   outputs/end_to_end_visuals/   generated meshes, metrics, and figures

V3_CKPT = os.environ.get(
    "V3_CKPT", os.path.join("checkpoints", "best_model_v3_silhouette.pth")
)
V6_CKPT = os.environ.get(
    "V6_CKPT", os.path.join("checkpoints", "best_model_v6a.pth")
)
NOGRAPH_CKPT = os.environ.get(
    "NOGRAPH_CKPT", os.path.join("checkpoints", "best_model_v3_no_graph.pth")
)
DIRECT_CKPT = os.environ.get(
    "DIRECT_CKPT", os.path.join("checkpoints", "best_direct_dense_bs8.pth")
)

SPLIT_FILE = os.environ.get(
    "SPLIT_FILE", os.path.join("configs", "split_ids.json")
)
IMAGE_ROOT = os.environ.get(
    "IMAGE_ROOT", os.path.join("data", "silhouettes", "train")
)
MESH_ROOT = os.environ.get(
    "MESH_ROOT", os.path.join("data", "meshes", "smplx")
)
REFERENCE_MESH = os.environ.get(
    "REFERENCE_MESH", os.path.join(MESH_ROOT, "0545", "mesh_smplx.obj")
)
OUTPUT_ROOT = os.environ.get(
    "OUTPUT_ROOT", os.path.join("outputs", "end_to_end_visuals")
)

os.makedirs(OUTPUT_ROOT, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_ROOT, "meshes"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_ROOT, "figures"), exist_ok=True)

if not os.path.isfile(SPLIT_FILE):
    raise FileNotFoundError(f"Split definition not found: {SPLIT_FILE}")
with open(SPLIT_FILE, "r", encoding="utf-8") as split_file:
    split = json.load(split_file)
if "test" not in split or not split["test"]:
    raise ValueError("The split file must contain a non-empty 'test' list.")


# ============================================================
# 2. DEVICE AND CHECKPOINTS
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

v3_ckpt = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
v6_ckpt = torch.load(V6_CKPT, map_location="cpu", weights_only=False)
ng_ckpt = torch.load(NOGRAPH_CKPT, map_location="cpu", weights_only=False)
dd_ckpt = torch.load(DIRECT_CKPT, map_location="cpu", weights_only=False)

anchor_indices = np.asarray(v3_ckpt["anchor_indices"], dtype=np.int64)
assert np.array_equal(anchor_indices, np.asarray(v6_ckpt["anchor_indices"]))
assert np.array_equal(anchor_indices, np.asarray(ng_ckpt["anchor_indices"]))
assert np.array_equal(anchor_indices, np.asarray(dd_ckpt["anchor_indices"]))

print("Anchor consistency: PASSED")
print("Number of anchors:", len(anchor_indices))


# ============================================================
# 3. REFERENCE MESH AND GRAPH
# ============================================================

reference = trimesh.load(REFERENCE_MESH, process=False)

reference_vertices = np.asarray(reference.vertices, dtype=np.float32)
faces = np.asarray(reference.faces, dtype=np.int64)
reference_edges = np.asarray(reference.edges_unique, dtype=np.int64)

assert reference_vertices.shape == (10475, 3)
assert faces.shape[1] == 3

anchor_template = reference_vertices[anchor_indices]

global_to_local = {
    int(vertex_id): local_id
    for local_id, vertex_id in enumerate(anchor_indices)
}

topology_edges = set()

for u, v in reference_edges:
    u = int(u)
    v = int(v)

    if u in global_to_local and v in global_to_local:
        a = global_to_local[u]
        b = global_to_local[v]

        if a != b:
            topology_edges.add((min(a, b), max(a, b)))

print("Topology anchor edges:", len(topology_edges))

tree = cKDTree(anchor_template)
_, knn_indices = tree.query(anchor_template, k=7)

graph_edges = set(topology_edges)

for i in range(len(anchor_indices)):
    for j in knn_indices[i, 1:]:
        j = int(j)

        if i != j:
            graph_edges.add((min(i, j), max(i, j)))

print("Total undirected graph edges:", len(graph_edges))

if len(topology_edges) != 21:
    raise RuntimeError(
        f"Expected 21 topology edges, got {len(topology_edges)}"
    )

if len(graph_edges) != 1710:
    raise RuntimeError(
        f"Expected 1710 graph edges, got {len(graph_edges)}. "
        "Check the reference mesh and graph construction."
    )

adj = np.zeros((512, 512), dtype=np.float32)

for i, j in graph_edges:
    adj[i, j] = 1.0
    adj[j, i] = 1.0

adj += np.eye(512, dtype=np.float32)

degree = adj.sum(axis=1, keepdims=True)
adj = adj / np.maximum(degree, 1e-8)

adjacency = torch.tensor(adj, dtype=torch.float32, device=device)

print("Graph adjacency:", tuple(adjacency.shape))


# ============================================================
# 4. NETWORK COMPONENTS
# ============================================================

def make_resnet_encoder():
    backbone = models.resnet50(weights=None)
    return nn.Sequential(*list(backbone.children())[:-1])


class GraphConv(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()

        self.linear_self = nn.Linear(hidden_dim, hidden_dim)
        self.linear_neigh = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, adjacency):
        neighbor_features = torch.matmul(adjacency, x)

        out = (
            self.linear_self(x)
            + self.linear_neigh(neighbor_features)
        )

        return F.relu(self.norm(out))


class GraphResidualRefiner(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()

        self.in_proj = nn.Linear(3, hidden_dim)

        self.gcn1 = GraphConv(hidden_dim)
        self.gcn2 = GraphConv(hidden_dim)
        self.gcn3 = GraphConv(hidden_dim)

        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )

    def forward(self, anchors, adjacency):
        h0 = F.relu(self.in_proj(anchors))

        h1 = self.gcn1(h0, adjacency)
        h2 = self.gcn2(h1, adjacency) + h1
        h3 = self.gcn3(h2, adjacency) + h2

        return self.out_proj(h3)


class SilhouetteGraphV3(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = make_resnet_encoder()

        self.regressor = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(512, 512 * 3)
        )

        self.graph_refiner = GraphResidualRefiner(128)

    def forward(self, image, adjacency):
        features = self.encoder(image).flatten(1)

        coarse = self.regressor(features)
        coarse = coarse.reshape(-1, 512, 3)

        delta = self.graph_refiner(coarse, adjacency)

        refined = coarse + 0.1 * delta

        return refined, coarse, delta


class NoGraphV3(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = make_resnet_encoder()

        self.regressor = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(512, 512 * 3)
        )

    def forward(self, image):
        features = self.encoder(image).flatten(1)

        anchors = self.regressor(features)

        return anchors.reshape(-1, 512, 3)


class DirectDenseModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Identity()

        self.regressor = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(512, 10475 * 3)
        )

    def forward(self, image):
        features = self.backbone(image)
        output = self.regressor(features)

        return output.reshape(-1, 10475, 3)


class V6ADecoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(512 * 3, 2048),
            nn.LayerNorm(2048),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(1024, 2048),
            nn.LayerNorm(2048),
            nn.ReLU(),
            nn.Dropout(0.10),

            nn.Linear(2048, 4096),
            nn.LayerNorm(4096),
            nn.ReLU(),

            nn.Linear(4096, 10475 * 3)
        )

    def forward(self, anchors):
        x = anchors.reshape(anchors.shape[0], -1)

        latent = self.encoder(x)
        output = self.decoder(latent)

        return output.reshape(-1, 10475, 3)


# ============================================================
# 5. LOAD MODELS
# ============================================================

model_graph = SilhouetteGraphV3().to(device)
model_nograph = NoGraphV3().to(device)
model_direct = DirectDenseModel().to(device)
model_decoder = V6ADecoder().to(device)

model_graph.load_state_dict(v3_ckpt["model_state_dict"], strict=True)
model_nograph.load_state_dict(ng_ckpt["model_state_dict"], strict=True)
model_direct.load_state_dict(dd_ckpt["model_state_dict"], strict=True)
model_decoder.load_state_dict(v6_ckpt["model_state_dict"], strict=True)

model_graph.eval()
model_nograph.eval()
model_direct.eval()
model_decoder.eval()

print("All four checkpoints loaded successfully.")


# ============================================================
# 6. INPUT AND MESH PREPROCESSING
# ============================================================

def load_silhouette(sid):
    path = os.path.join(
        IMAGE_ROOT,
        str(sid),
        "view_000_mask.png"
    )

    image = Image.open(path).convert("L")
    original = np.asarray(image).copy()

    image = image.resize(
        (224, 224),
        resample=Image.Resampling.BILINEAR
    )

    image = np.asarray(image, dtype=np.float32) / 255.0

    image = np.repeat(image[None, :, :], 3, axis=0)

    tensor = torch.from_numpy(image).unsqueeze(0)

    return tensor.to(device), original


def load_ground_truth(sid):
    path = os.path.join(
        MESH_ROOT,
        str(sid),
        "mesh_smplx.obj"
    )

    mesh = trimesh.load(path, process=False)

    vertices = np.asarray(mesh.vertices, dtype=np.float32)

    if vertices.shape != (10475, 3):
        raise ValueError(
            f"Unexpected vertex shape for {sid}: {vertices.shape}"
        )

    center = vertices.mean(axis=0, keepdims=True)
    vertices = vertices - center

    scale = np.linalg.norm(vertices, axis=1).max()

    if scale < 1e-8:
        raise ValueError(f"Invalid mesh scale for {sid}")

    vertices = vertices / scale

    return vertices.astype(np.float32)


# ============================================================
# 7. METRIC AND INFERENCE
# ============================================================

def compute_pve(pred, gt):
    return float(
        np.linalg.norm(pred - gt, axis=1).mean()
    )


results = []

print("\nStarting full test-set inference...")

with torch.inference_mode():

    for sid in tqdm(split["test"]):

        image_tensor, original_mask = load_silhouette(sid)

        gt = load_ground_truth(sid)

        graph_anchors, coarse_anchors, graph_delta = model_graph(
            image_tensor,
            adjacency
        )

        nograph_anchors = model_nograph(image_tensor)

        direct_mesh = model_direct(image_tensor)

        graph_mesh = model_decoder(graph_anchors)
        nograph_mesh = model_decoder(nograph_anchors)

        graph_mesh = graph_mesh[0].cpu().numpy()
        nograph_mesh = nograph_mesh[0].cpu().numpy()
        direct_mesh = direct_mesh[0].cpu().numpy()

        graph_anchors_np = graph_anchors[0].cpu().numpy()
        nograph_anchors_np = nograph_anchors[0].cpu().numpy()

        graph_pve = compute_pve(graph_mesh, gt)
        nograph_pve = compute_pve(nograph_mesh, gt)
        direct_pve = compute_pve(direct_mesh, gt)

        results.append({
            "sample_id": str(sid),
            "graph_pve": graph_pve,
            "nograph_pve": nograph_pve,
            "direct_pve": direct_pve
        })

        sample_dir = os.path.join(
            OUTPUT_ROOT, "meshes", str(sid)
        )

        os.makedirs(sample_dir, exist_ok=True)

        trimesh.Trimesh(
            vertices=gt,
            faces=faces,
            process=False
        ).export(os.path.join(sample_dir, "ground_truth.obj"))

        trimesh.Trimesh(
            vertices=graph_mesh,
            faces=faces,
            process=False
        ).export(os.path.join(sample_dir, "proposed_graph.obj"))

        trimesh.Trimesh(
            vertices=nograph_mesh,
            faces=faces,
            process=False
        ).export(os.path.join(sample_dir, "no_graph.obj"))

        trimesh.Trimesh(
            vertices=direct_mesh,
            faces=faces,
            process=False
        ).export(os.path.join(sample_dir, "direct_dense.obj"))

        np.savez_compressed(
            os.path.join(sample_dir, "anchors.npz"),
            graph=graph_anchors_np,
            nograph=nograph_anchors_np
        )


# ============================================================
# 8. SAVE METRICS AND SELECT REPRESENTATIVE SAMPLES
# ============================================================

df = pd.DataFrame(results)

csv_path = os.path.join(
    OUTPUT_ROOT, "all_test_sample_pve.csv"
)

df.to_csv(csv_path, index=False)

json_path = os.path.join(
    OUTPUT_ROOT, "all_test_sample_pve.json"
)

df.to_json(json_path, orient="records", indent=2)

best_id = str(
    df.loc[df["graph_pve"].idxmin(), "sample_id"]
)

median_id = str(
    df.iloc[
        np.abs(
            df["graph_pve"] - df["graph_pve"].median()
        ).argmin()
    ]["sample_id"]
)

worst_id = str(
    df.loc[df["graph_pve"].idxmax(), "sample_id"]
)

selected_ids = [best_id, median_id, worst_id]

print("\nSelected representative samples:")
print("Best:", best_id)
print("Median:", median_id)
print("Worst:", worst_id)

print("\nMean PVE:")
print(df[["graph_pve", "nograph_pve", "direct_pve"]].mean())

print("\nOfficial proposed PVE reference: approximately 0.082366")
print("New proposed PVE:", df["graph_pve"].mean())

if abs(df["graph_pve"].mean() - 0.082366) > 0.005:
    print(
        "WARNING: Proposed PVE differs from the previous official result. "
        "Check preprocessing and graph reconstruction before using figures."
    )


# ============================================================
# 9. MESH RENDERING FUNCTION
# ============================================================

def render_mesh(ax, vertices, faces, view="front"):

    triangles = vertices[faces]

    normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0]
    )

    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norm, 1e-8)

    light = np.array([0.35, -0.55, 0.75], dtype=np.float32)
    light = light / np.linalg.norm(light)

    intensity = np.abs(normals @ light)
    intensity = 0.35 + 0.65 * intensity

    base_color = np.array([0.68, 0.71, 0.75])
    face_colors = np.clip(
        intensity[:, None] * base_color[None, :],
        0,
        1
    )

    collection = Poly3DCollection(
        triangles,
        facecolors=face_colors,
        edgecolors="none",
        linewidths=0,
        antialiased=False
    )

    ax.add_collection3d(collection)

    center = vertices.mean(axis=0)
    extent = np.max(np.ptp(vertices, axis=0)) * 0.56

    ax.set_xlim(center[0] - extent, center[0] + extent)
    ax.set_ylim(center[1] - extent, center[1] + extent)
    ax.set_zlim(center[2] - extent, center[2] + extent)

    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("ortho")
    ax.set_axis_off()

    if view == "front":
        ax.view_init(elev=0, azim=-90)
    elif view == "side":
        ax.view_init(elev=0, azim=0)
    elif view == "back":
        ax.view_init(elev=0, azim=90)


# ============================================================
# 10. FIGURE 1: SILHOUETTE AND THREE-METHOD COMPARISON
# ============================================================

fig = plt.figure(figsize=(19, 12))

column_titles = [
    "Input Silhouette",
    "Ground Truth",
    "Direct Dense",
    "No Graph Refinement",
    "Proposed Graph"
]

for row, sid in enumerate(selected_ids):

    image_path = os.path.join(
        IMAGE_ROOT, sid, "view_000_mask.png"
    )

    mask = Image.open(image_path).convert("L")

    sample_dir = os.path.join(
        OUTPUT_ROOT, "meshes", sid
    )

    gt = trimesh.load(
        os.path.join(sample_dir, "ground_truth.obj"),
        process=False
    ).vertices

    direct = trimesh.load(
        os.path.join(sample_dir, "direct_dense.obj"),
        process=False
    ).vertices

    nograph = trimesh.load(
        os.path.join(sample_dir, "no_graph.obj"),
        process=False
    ).vertices

    proposed = trimesh.load(
        os.path.join(sample_dir, "proposed_graph.obj"),
        process=False
    ).vertices

    models_for_row = [
        ("gt", gt),
        ("direct", direct),
        ("nograph", nograph),
        ("proposed", proposed)
    ]

    ax = fig.add_subplot(3, 5, row * 5 + 1)
    ax.imshow(mask, cmap="gray")
    ax.set_title(
        f"{sid}\n{column_titles[0]}",
        fontsize=10
    )
    ax.axis("off")

    for col, (name, vertices) in enumerate(models_for_row, start=2):

        ax = fig.add_subplot(
            3, 5, row * 5 + col, projection="3d"
        )

        render_mesh(ax, vertices, faces, "front")

        pve_value = df.loc[
            df["sample_id"] == sid,
            {
                "direct": "direct_pve",
                "nograph": "nograph_pve",
                "proposed": "graph_pve"
            }.get(name, "graph_pve")
        ].values[0] if name != "gt" else None

        title = column_titles[col - 1]

        if pve_value is not None:
            title += f"\nPVE={pve_value:.4f}"

        ax.set_title(title, fontsize=10)

fig.suptitle(
    "Silhouette-based End-to-End 3D Human Reconstruction",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])

comparison_path = os.path.join(
    OUTPUT_ROOT,
    "figures",
    "end_to_end_method_comparison.png"
)

plt.savefig(
    comparison_path,
    dpi=400,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)


# ============================================================
# 11. FIGURE 2: MULTI-VIEW GROUND TRUTH VS PROPOSED
# ============================================================

fig = plt.figure(figsize=(18, 12))

views = ["front", "side", "back"]

for row, sid in enumerate(selected_ids):

    sample_dir = os.path.join(
        OUTPUT_ROOT, "meshes", sid
    )

    gt = trimesh.load(
        os.path.join(sample_dir, "ground_truth.obj"),
        process=False
    ).vertices

    proposed = trimesh.load(
        os.path.join(sample_dir, "proposed_graph.obj"),
        process=False
    ).vertices

    for col, view in enumerate(views):

        ax = fig.add_subplot(
            3, 6, row * 6 + col + 1,
            projection="3d"
        )

        render_mesh(ax, gt, faces, view)

        if row == 0:
            ax.set_title(
                f"Ground Truth - {view.title()}",
                fontsize=10
            )

        ax = fig.add_subplot(
            3, 6, row * 6 + col + 4,
            projection="3d"
        )

        render_mesh(ax, proposed, faces, view)

        if row == 0:
            ax.set_title(
                f"Proposed - {view.title()}",
                fontsize=10
            )

    fig.text(
        0.01,
        0.80 - row * 0.29,
        sid,
        fontsize=11,
        fontweight="bold"
    )

fig.suptitle(
    "Multi-view Evaluation of Ground-truth and Reconstructed Meshes",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0.02, 0, 1, 0.95])

multiview_path = os.path.join(
    OUTPUT_ROOT,
    "figures",
    "ground_truth_vs_proposed_multiview.png"
)

plt.savefig(
    multiview_path,
    dpi=400,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)


# ============================================================
# 12. FINISH
# ============================================================

print("\n" + "=" * 75)
print("END-TO-END VISUALIZATION COMPLETED")
print("=" * 75)

print("Output directory:", OUTPUT_ROOT)
print("Comparison figure:", comparison_path)
print("Multi-view figure:", multiview_path)
print("PVE CSV:", csv_path)
print("Selected samples:", selected_ids)
print("All test meshes saved.")

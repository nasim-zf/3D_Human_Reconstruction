import os
import gc
import csv
import json
import random
import warnings
import itertools
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from tqdm import tqdm
from scipy.spatial import cKDTree

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

# All paths are repository-relative by default and can be overridden with
# environment variables when running on a different machine.
DATA_ROOT = Path(os.environ.get(
    "DATA_ROOT", str(Path("data") / "2k2k_rendered_external_eval")
))

GT_ROOT = Path(os.environ.get(
    "GT_ROOT", str(Path("data") / "2k2k_ground_truth")
))

OUTPUT_ROOT = Path(os.environ.get(
    "OUTPUT_ROOT", str(Path("outputs") / "2k2k_external_eval_v3_v6a")
))

V3_CKPT = Path(os.environ.get(
    "V3_CKPT", str(Path("checkpoints") / "v3" / "best_model_v3_silhouette.pth")
))

V6_CKPT = Path(os.environ.get(
    "V6_CKPT", str(Path("checkpoints") / "v6a" / "best_model_v6a.pth")
))

ANCHOR_PATH = Path(os.environ.get(
    "ANCHOR_PATH", str(Path("configs") / "anchor_indices_512.npy")
))

REFERENCE_MESH = Path(os.environ.get(
    "REFERENCE_MESH",
    str(Path("data") / "meshes" / "smplx" / "0545" / "mesh_smplx.obj")
))

# Optional path to a previously saved 100-subject selection JSON. If unset,
# the script reuses OUTPUT_ROOT/selected_2k2k_subjects_100.json when present.
PREVIOUS_SELECTION_PATH = os.environ.get("PREVIOUS_SELECTION_PATH")


def sanitize_error(exc):
    """Keep useful error details while masking configured local paths."""
    message = str(exc)
    configured_paths = [
        DATA_ROOT, GT_ROOT, OUTPUT_ROOT, V3_CKPT, V6_CKPT,
        ANCHOR_PATH, REFERENCE_MESH,
    ]
    for path in configured_paths:
        candidates = {str(path)}
        try:
            candidates.add(str(path.resolve()))
        except OSError:
            pass
        for candidate in sorted(candidates, key=len, reverse=True):
            if candidate:
                message = message.replace(candidate, f"<{path.name or 'configured_path'}>")
    return f"{type(exc).__name__}: {message}"

NUM_SUBJECTS = 100
NUM_CALIBRATION = 10
NUM_TEST = 90

if NUM_CALIBRATION + NUM_TEST != NUM_SUBJECTS:
    raise ValueError(
        "NUM_CALIBRATION + NUM_TEST must equal NUM_SUBJECTS."
    )

SEED = 42
VIEW_INDEX = 0

NUM_ANCHORS = 512
NUM_VERTICES = 10475

IMG_SIZE = 224
BATCH_SIZE = 4
CHAMFER_POINTS = 10000

MASK_POLARITY = "auto"

SAVE_ALL_PREDICTIONS = True
SAVE_QUALITATIVE_MESHES = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True


# ============================================================
# 2. CHECK REQUIRED FILES
# ============================================================

required = {
    "DATA_ROOT": DATA_ROOT,
    "GT_ROOT": GT_ROOT,
    "V3_CKPT": V3_CKPT,
    "V6_CKPT": V6_CKPT,
    "REFERENCE_MESH": REFERENCE_MESH
}

for name, path in required.items():
    if not path.exists():
        raise FileNotFoundError(
            f"{name} not found: {path}"
        )

print("=" * 90)
print("2K2K CROSS-DATASET EVALUATION — NEW V3 + NEW V6-A")
print("=" * 90)

print("Device:", DEVICE)
print("V3 checkpoint:", V3_CKPT.name)
print("V6-A checkpoint:", V6_CKPT.name)
print("Mask root:", DATA_ROOT)
print("GT root:", GT_ROOT)
print("Output:", OUTPUT_ROOT)


# ============================================================
# 3. LOAD CHECKPOINTS
# ============================================================

def safe_torch_load(path, device):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        return torch.load(
            path,
            map_location=device
        )


v3_checkpoint = safe_torch_load(V3_CKPT, DEVICE)
v6_checkpoint = safe_torch_load(V6_CKPT, DEVICE)


def to_numpy_indices(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()

    return np.asarray(value, dtype=np.int64).reshape(-1)


def extract_state_dict(checkpoint):
    for key in (
        "model_state_dict",
        "state_dict",
        "model",
        "net"
    ):
        if (
            isinstance(checkpoint, dict)
            and key in checkpoint
            and isinstance(checkpoint[key], dict)
        ):
            state = checkpoint[key]
            break
    else:
        state = checkpoint

    cleaned = {}

    for key, value in state.items():
        new_key = key

        for prefix in ("module.", "model."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]

        cleaned[new_key] = value

    return cleaned


def get_checkpoint_anchors(checkpoint):
    if not isinstance(checkpoint, dict):
        return None

    if "anchor_indices" not in checkpoint:
        return None

    return to_numpy_indices(
        checkpoint["anchor_indices"]
    )


v3_anchor_indices = get_checkpoint_anchors(
    v3_checkpoint
)

v6_anchor_indices = get_checkpoint_anchors(
    v6_checkpoint
)

if v3_anchor_indices is not None:
    anchor_indices = v3_anchor_indices.copy()

elif v6_anchor_indices is not None:
    anchor_indices = v6_anchor_indices.copy()

elif ANCHOR_PATH.exists():
    anchor_indices = np.load(
        ANCHOR_PATH
    ).astype(np.int64).reshape(-1)

else:
    raise FileNotFoundError(
        "Anchor indices were not found in either checkpoint "
        "or in anchor_indices_512.npy."
    )

if v3_anchor_indices is not None:
    if not np.array_equal(
        v3_anchor_indices,
        anchor_indices
    ):
        raise ValueError(
            "V3 checkpoint anchor indices do not match."
        )

if v6_anchor_indices is not None:
    if not np.array_equal(
        v6_anchor_indices,
        anchor_indices
    ):
        raise ValueError(
            "V6-A checkpoint anchor indices do not match."
        )

if len(anchor_indices) != NUM_ANCHORS:
    raise ValueError(
        f"Expected {NUM_ANCHORS} anchors, "
        f"found {len(anchor_indices)}."
    )

if (
    anchor_indices.min() < 0
    or anchor_indices.max() >= NUM_VERTICES
):
    raise ValueError(
        "Anchor indices are outside the SMPL-X vertex range."
    )


# ============================================================
# 4. LOAD REFERENCE SMPL-X MESH
# ============================================================

reference_mesh = trimesh.load(
    REFERENCE_MESH,
    process=False
)

reference_vertices = np.asarray(
    reference_mesh.vertices,
    dtype=np.float32
)

reference_faces = np.asarray(
    reference_mesh.faces,
    dtype=np.int64
)

if reference_vertices.shape != (
    NUM_VERTICES,
    3
):
    raise ValueError(
        f"Reference vertex shape is "
        f"{reference_vertices.shape}"
    )

if (
    reference_faces.ndim != 2
    or reference_faces.shape[1] != 3
):
    raise ValueError(
        "Reference mesh must contain triangular faces."
    )

if (
    reference_faces.min() < 0
    or reference_faces.max() >= NUM_VERTICES
):
    raise ValueError(
        "Reference face indices are invalid."
    )


# ============================================================
# 5. BUILD ANCHOR GRAPH
# ============================================================

def build_anchor_graph(
    anchor_indices,
    vertices,
    faces,
    k=6
):
    anchor_indices = np.asarray(
        anchor_indices,
        dtype=np.int64
    )

    anchor_set = set(
        anchor_indices.tolist()
    )

    index_map = {
        int(v): i
        for i, v in enumerate(anchor_indices)
    }

    edge_set = set()

    for face in faces:
        for a, b in (
            (face[0], face[1]),
            (face[1], face[2]),
            (face[2], face[0])
        ):
            a = int(a)
            b = int(b)

            if a in anchor_set and b in anchor_set:
                ia = index_map[a]
                ib = index_map[b]

                if ia != ib:
                    edge_set.add(
                        tuple(sorted((ia, ib)))
                    )

    real_mesh_edges = len(edge_set)

    anchor_points = vertices[anchor_indices]

    tree = cKDTree(anchor_points)

    for i in range(len(anchor_indices)):
        _, neighbors = tree.query(
            anchor_points[i],
            k=min(k + 1, len(anchor_indices))
        )

        for j in np.atleast_1d(neighbors)[1:]:
            j = int(j)

            if i != j:
                edge_set.add(
                    tuple(sorted((i, j)))
                )

    edges = np.asarray(
        sorted(edge_set),
        dtype=np.int64
    )

    adjacency = np.zeros(
        (
            len(anchor_indices),
            len(anchor_indices)
        ),
        dtype=np.float32
    )

    for i, j in edges:
        adjacency[i, j] = 1.0
        adjacency[j, i] = 1.0

    adjacency += np.eye(
        len(anchor_indices),
        dtype=np.float32
    )

    adjacency /= np.maximum(
        adjacency.sum(axis=1, keepdims=True),
        1.0
    )

    print("Anchor graph mesh edges:", real_mesh_edges)
    print("Anchor graph total edges:", len(edges))
    print(
        "Anchor graph average degree:",
        2 * len(edges) / len(anchor_indices)
    )

    return torch.tensor(
        adjacency,
        dtype=torch.float32
    )


A = build_anchor_graph(
    anchor_indices,
    reference_vertices,
    reference_faces,
    k=6
).to(DEVICE)


# ============================================================
# 6. BUILD FULL MESH EDGES
# ============================================================

def build_unique_edges(faces):
    edges = np.concatenate(
        [
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]]
        ],
        axis=0
    )

    return np.unique(
        np.sort(edges, axis=1),
        axis=0
    ).astype(np.int64)


mesh_edges = build_unique_edges(
    reference_faces
)

print("Full mesh unique edges:", len(mesh_edges))


# ============================================================
# 7. MODEL ARCHITECTURES
# ============================================================

class GraphConv(nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.linear_self = nn.Linear(
            in_dim,
            out_dim
        )

        self.linear_neigh = nn.Linear(
            in_dim,
            out_dim
        )

        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, adjacency):
        neighbors = torch.einsum(
            "ij,bjf->bif",
            adjacency,
            x
        )

        out = (
            self.linear_self(x)
            +
            self.linear_neigh(neighbors)
        )

        return F.relu(
            self.norm(out),
            inplace=False
        )


class GraphResidualRefiner(nn.Module):

    def __init__(self, hidden_dim=128):
        super().__init__()

        self.in_proj = nn.Linear(
            3,
            hidden_dim
        )

        self.gcn1 = GraphConv(
            hidden_dim,
            hidden_dim
        )

        self.gcn2 = GraphConv(
            hidden_dim,
            hidden_dim
        )

        self.gcn3 = GraphConv(
            hidden_dim,
            hidden_dim
        )

        self.out_proj = nn.Sequential(
            nn.Linear(
                hidden_dim,
                hidden_dim
            ),
            nn.ReLU(inplace=True),
            nn.Linear(
                hidden_dim,
                3
            )
        )

    def forward(self, coarse, adjacency):
        h = self.in_proj(coarse)

        h1 = self.gcn1(
            h,
            adjacency
        )

        h2 = (
            self.gcn2(h1, adjacency)
            +
            h1
        )

        h3 = (
            self.gcn3(h2, adjacency)
            +
            h2
        )

        return self.out_proj(h3)


class LiteHumanNetV3(nn.Module):

    def __init__(self, num_anchors=512):
        super().__init__()

        backbone = models.resnet50(
            weights=None
        )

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

            nn.Linear(
                512,
                num_anchors * 3
            )
        )

        self.graph_refiner = GraphResidualRefiner(
            128
        )

        self.num_anchors = num_anchors

    def forward(self, x, adjacency):
        features = self.encoder(x).flatten(1)

        coarse = self.regressor(
            features
        ).view(
            -1,
            self.num_anchors,
            3
        )

        delta = self.graph_refiner(
            coarse,
            adjacency
        )

        refined = coarse + 0.1 * delta

        return refined, coarse, delta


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
            nn.Linear(
                num_anchors * 3,
                2048
            ),
            nn.LayerNorm(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),

            nn.Linear(
                2048,
                latent_dim
            ),
            nn.LayerNorm(latent_dim),
            nn.ReLU(inplace=True)
        )

        self.decoder = nn.Sequential(
            nn.Linear(
                latent_dim,
                2048
            ),
            nn.LayerNorm(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),

            nn.Linear(
                2048,
                4096
            ),
            nn.LayerNorm(4096),
            nn.ReLU(inplace=True),

            nn.Linear(
                4096,
                num_vertices * 3
            )
        )

    def forward(self, anchors):
        z = self.encoder(
            anchors.reshape(
                anchors.shape[0],
                -1
            )
        )

        return self.decoder(z).view(
            -1,
            self.num_vertices,
            3
        )


# ============================================================
# 8. LOAD MODELS STRICTLY
# ============================================================

v3_model = LiteHumanNetV3(
    NUM_ANCHORS
).to(DEVICE)

v3_model.load_state_dict(
    extract_state_dict(v3_checkpoint),
    strict=True
)

v3_model.eval()


v6_decoder = AnchorToMeshDecoder(
    NUM_ANCHORS,
    NUM_VERTICES,
    1024
).to(DEVICE)

v6_decoder.load_state_dict(
    extract_state_dict(v6_checkpoint),
    strict=True
)

v6_decoder.eval()


print("V3 epoch:", v3_checkpoint.get("epoch"))
print("V6-A epoch:", v6_checkpoint.get("epoch"))
print("Both checkpoints loaded strictly.")
print("Anchor indices obtained and matched.")


# ============================================================
# 9. FILE DISCOVERY — MASKS AND GT IN SEPARATE ROOTS
# ============================================================

def inspect_subject(subject_id):

    mask_path = (
        DATA_ROOT
        / subject_id
        / "views"
        / f"view_{VIEW_INDEX:03d}_mask.png"
    )

    gt_path = (
        GT_ROOT
        / subject_id
        / "smplx10475_rigid_mesh.obj"
    )

    if not mask_path.is_file():
        return None

    if not gt_path.is_file():
        return None

    try:
        gt_mesh = trimesh.load(
            str(gt_path),
            process=False
        )

        gt_vertices = np.asarray(
            gt_mesh.vertices,
            dtype=np.float32
        )

        gt_faces = np.asarray(
            gt_mesh.faces,
            dtype=np.int64
        )

        if gt_vertices.shape != (
            NUM_VERTICES,
            3
        ):
            return None

        if (
            gt_faces.ndim != 2
            or gt_faces.shape[1] != 3
        ):
            return None

        if (
            gt_faces.min() < 0
            or gt_faces.max() >= NUM_VERTICES
        ):
            return None

        return {
            "subject_id": subject_id,
            "mask_path": mask_path,
            "gt_path": gt_path,
            "gt_raw": gt_vertices,
            "gt_faces": gt_faces
        }

    except Exception:
        return None


print("\nDiscovering 2K2K subjects...")

if not DATA_ROOT.is_dir():
    raise FileNotFoundError(
        f"Mask root does not exist: {DATA_ROOT}"
    )

if not GT_ROOT.is_dir():
    raise FileNotFoundError(
        f"GT root does not exist: {GT_ROOT}"
    )

subject_ids_available = sorted(
    [
        p.name
        for p in DATA_ROOT.iterdir()
        if p.is_dir()
    ]
)

valid_subjects = []

for subject_id in tqdm(
    subject_ids_available,
    desc="Checking subjects"
):
    info = inspect_subject(subject_id)

    if info is not None:
        valid_subjects.append(info)

print(
    "Subjects with both mask and GT:",
    len(valid_subjects)
)

if len(valid_subjects) < NUM_SUBJECTS:
    raise RuntimeError(
        f"Only {len(valid_subjects)} valid subjects found. "
        f"Expected at least {NUM_SUBJECTS}.\n"
        f"Mask root: {DATA_ROOT}\n"
        f"GT root: {GT_ROOT}"
    )

subject_lookup = {
    item["subject_id"]: item
    for item in valid_subjects
}


# ============================================================
# 10. REUSE PREVIOUS SUBJECT SELECTION
# ============================================================

selection_file = (
    OUTPUT_ROOT
    / "selected_2k2k_subjects_100.json"
)

previous_selection_candidates = [selection_file]

if PREVIOUS_SELECTION_PATH:
    previous_selection_candidates.insert(0, Path(PREVIOUS_SELECTION_PATH))

existing_selection = next(
    (
        p for p in previous_selection_candidates
        if p.is_file()
    ),
    None
)

if existing_selection is not None:

    saved = json.loads(
        existing_selection.read_text(
            encoding="utf-8"
        )
    )

    saved_ids = saved["subject_ids"]

    missing_ids = [
        sid for sid in saved_ids
        if sid not in subject_lookup
    ]

    if missing_ids:
        raise RuntimeError(
            "Some subjects from the saved 100-subject "
            "selection are missing from the current data roots: "
            + ", ".join(missing_ids)
        )

    if len(saved_ids) != NUM_SUBJECTS:
        raise RuntimeError(
            f"Saved selection contains {len(saved_ids)} subjects, "
            f"expected {NUM_SUBJECTS}."
        )

    selected_ids = list(saved_ids)

    print(
        "Reusing saved subject selection:",
        existing_selection
    )

else:

    rng = np.random.default_rng(SEED)

    available_ids = [
        item["subject_id"]
        for item in valid_subjects
    ]

    chosen_indices = rng.choice(
        len(available_ids),
        NUM_SUBJECTS,
        replace=False
    )

    selected_ids = sorted(
        [
            available_ids[i]
            for i in chosen_indices
        ]
    )

    selection_file.write_text(
        json.dumps(
            {
                "dataset": "2K2K",
                "protocol": (
                    "External evaluation; "
                    "10 calibration and 90 independent test subjects"
                ),
                "seed": SEED,
                "subject_ids": selected_ids
            },
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        "Created new deterministic subject selection:",
        selection_file
    )


selected = [
    subject_lookup[sid]
    for sid in selected_ids
]

calibration_ids = selected_ids[:NUM_CALIBRATION]
test_ids = selected_ids[NUM_CALIBRATION:]

print("\nSubject split:")
print("Total:", len(selected_ids))
print("Calibration:", len(calibration_ids))
print("Independent test:", len(test_ids))
print("Calibration IDs:", calibration_ids)


# ============================================================
# 11. SILHOUETTE PREPROCESSING
# ============================================================

def prepare_silhouette(mask_path):

    image = Image.open(
        mask_path
    ).convert("L")

    arr = np.asarray(
        image,
        dtype=np.uint8
    )

    binary = (
        arr > 127
    ).astype(np.uint8)

    if MASK_POLARITY == "white_foreground":
        foreground = binary

    elif MASK_POLARITY == "black_foreground":
        foreground = 1 - binary

    elif MASK_POLARITY == "auto":
        foreground = (
            binary
            if binary.mean() <= 0.5
            else 1 - binary
        )

    else:
        raise ValueError(
            "Invalid MASK_POLARITY."
        )

    mask = Image.fromarray(
        (foreground * 255).astype(np.uint8),
        mode="L"
    )

    mask = mask.resize(
        (IMG_SIZE, IMG_SIZE),
        Image.Resampling.BILINEAR
    )

    resized = (
        np.asarray(
            mask,
            dtype=np.float32
        ) / 255.0
    )

    tensor = torch.from_numpy(
        resized
    ).unsqueeze(0).repeat(
        3,
        1,
        1
    )

    return (
        tensor,
        (foreground * 255).astype(np.uint8)
    )


# ============================================================
# 12. GEOMETRY AND METRIC FUNCTIONS
# ============================================================

def normalize_vertices(vertices):

    center = vertices.mean(
        axis=0
    )

    centered = vertices - center

    scale = np.linalg.norm(
        centered,
        axis=1
    ).max()

    if scale < 1e-8:
        scale = 1.0

    normalized = centered / scale

    return (
        normalized.astype(np.float32),
        center.astype(np.float32),
        float(scale)
    )


def similarity_align(pred, gt):

    pred = np.asarray(
        pred,
        dtype=np.float64
    )

    gt = np.asarray(
        gt,
        dtype=np.float64
    )

    pm = pred.mean(axis=0)
    gm = gt.mean(axis=0)

    pc = pred - pm
    gc = gt - gm

    covariance = (
        pc.T @ gc
    ) / len(pred)

    U, singular, Vt = np.linalg.svd(
        covariance
    )

    correction = np.eye(3)

    if np.linalg.det(U @ Vt) < 0:
        correction[-1, -1] = -1

    rotation = (
        U @ correction @ Vt
    )

    variance = np.mean(
        np.sum(pc ** 2, axis=1)
    )

    scale = (
        np.sum(
            singular * np.diag(correction)
        )
        /
        max(variance, 1e-12)
    )

    translation = (
        gm - scale * (pm @ rotation)
    )

    return (
        scale * (pred @ rotation)
        + translation
    ).astype(np.float32)


def pve(pred, gt):

    return float(
        np.linalg.norm(
            pred - gt,
            axis=1
        ).mean()
    )


def edge_error(pred, gt, edges):

    lp = np.linalg.norm(
        pred[edges[:, 0]]
        -
        pred[edges[:, 1]],
        axis=1
    )

    lg = np.linalg.norm(
        gt[edges[:, 0]]
        -
        gt[edges[:, 1]],
        axis=1
    )

    return float(
        np.abs(lp - lg).mean()
    )


def sample_surface(
    vertices,
    faces,
    count,
    seed
):

    rng = np.random.default_rng(
        seed
    )

    triangles = vertices[faces]

    areas = 0.5 * np.linalg.norm(
        np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0]
        ),
        axis=1
    )

    if (
        len(areas) == 0
        or areas.sum() <= 1e-12
    ):
        return vertices[
            rng.choice(
                len(vertices),
                count,
                replace=True
            )
        ]

    face_ids = rng.choice(
        len(faces),
        count,
        replace=True,
        p=areas / areas.sum()
    )

    tri = triangles[face_ids]

    r1 = np.sqrt(
        rng.random(count)
    )

    r2 = rng.random(count)

    a = 1 - r1
    b = r1 * (1 - r2)
    c = r1 * r2

    return (
        a[:, None] * tri[:, 0]
        +
        b[:, None] * tri[:, 1]
        +
        c[:, None] * tri[:, 2]
    ).astype(np.float32)


def chamfer(
    pred,
    gt,
    pred_faces,
    gt_faces,
    seed
):

    pp = sample_surface(
        pred,
        pred_faces,
        CHAMFER_POINTS,
        seed
    )

    gp = sample_surface(
        gt,
        gt_faces,
        CHAMFER_POINTS,
        seed + 100000
    )

    d1 = cKDTree(gp).query(
        pp,
        k=1,
        workers=-1
    )[0]

    d2 = cKDTree(pp).query(
        gp,
        k=1,
        workers=-1
    )[0]

    return float(
        0.5 * (
            d1.mean()
            +
            d2.mean()
        )
    )


def vertex_normals(
    vertices,
    faces
):

    tri = vertices[faces]

    fn = np.cross(
        tri[:, 1] - tri[:, 0],
        tri[:, 2] - tri[:, 0]
    )

    fn /= np.maximum(
        np.linalg.norm(
            fn,
            axis=1,
            keepdims=True
        ),
        1e-12
    )

    vn = np.zeros_like(
        vertices,
        dtype=np.float64
    )

    np.add.at(
        vn,
        faces[:, 0],
        fn
    )

    np.add.at(
        vn,
        faces[:, 1],
        fn
    )

    np.add.at(
        vn,
        faces[:, 2],
        fn
    )

    vn /= np.maximum(
        np.linalg.norm(
            vn,
            axis=1,
            keepdims=True
        ),
        1e-12
    )

    return vn.astype(np.float32)


def normal_consistency(
    pred,
    gt,
    pred_faces,
    gt_faces
):

    pn = vertex_normals(
        pred,
        pred_faces
    )

    gn = vertex_normals(
        gt,
        gt_faces
    )

    cosine = np.clip(
        np.sum(pn * gn, axis=1),
        -1,
        1
    )

    return float(
        np.abs(cosine).mean()
    )


def save_ply(
    path,
    vertices,
    faces
):

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False
    )

    mesh.export(str(path))


# ============================================================
# 13. GENERATE 48 SIGNED AXIS PERMUTATIONS
# ============================================================

def generate_axis_transforms():

    transforms = []

    for permutation in itertools.permutations(
        range(3)
    ):

        for signs in itertools.product(
            [-1, 1],
            repeat=3
        ):

            transforms.append(
                {
                    "permutation": list(permutation),
                    "signs": list(signs)
                }
            )

    if len(transforms) != 48:
        raise RuntimeError(
            "Expected 48 signed axis permutations."
        )

    return transforms


def apply_axis_transform(
    points,
    transform
):

    permutation = transform["permutation"]
    signs = np.asarray(
        transform["signs"],
        dtype=np.float32
    )

    return (
        points[:, permutation]
        *
        signs[None, :]
    ).astype(np.float32)


axis_transforms = generate_axis_transforms()


# ============================================================
# 14. INFERENCE
# ============================================================

@torch.inference_mode()
def infer_batch(images):

    anchors, coarse, delta = v3_model(
        images,
        A
    )

    vertices = v6_decoder(
        anchors
    )

    return (
        anchors,
        coarse,
        delta,
        vertices
    )


pred_dir = OUTPUT_ROOT / "predictions"
pred_dir.mkdir(
    parents=True,
    exist_ok=True
)

raw_predictions = []
failures = []


# ============================================================
# 15. RUN MODEL ON ALL 100 SUBJECTS
# ============================================================

for start in tqdm(
    range(
        0,
        len(selected),
        BATCH_SIZE
    ),
    desc="2K2K inference"
):

    batch_items = selected[
        start:start + BATCH_SIZE
    ]

    images = []
    metadata = []

    for item in batch_items:

        try:
            image_tensor, mask_original = prepare_silhouette(
                item["mask_path"]
            )

            gt_norm, center, scale = normalize_vertices(
                item["gt_raw"]
            )

            images.append(image_tensor)

            metadata.append(
                {
                    **item,
                    "gt": gt_norm,
                    "center": center,
                    "scale": scale,
                    "mask": mask_original
                }
            )

        except Exception as exc:

            failures.append(
                {
                    "subject_id": item["subject_id"],
                    "stage": "preprocessing",
                    "error": sanitize_error(exc)
                }
            )

    if not images:
        continue

    image_batch = torch.stack(
        images
    ).to(
        DEVICE,
        dtype=torch.float32
    )

    try:

        (
            anchors_t,
            coarse_t,
            delta_t,
            vertices_t
        ) = infer_batch(image_batch)

        anchors_batch = anchors_t.cpu().numpy()
        coarse_batch = coarse_t.cpu().numpy()
        delta_batch = delta_t.cpu().numpy()
        vertices_batch = vertices_t.cpu().numpy()

    except Exception as exc:

        for item in metadata:

            failures.append(
                {
                    "subject_id": item["subject_id"],
                    "stage": "inference",
                    "error": sanitize_error(exc)
                }
            )

        del image_batch
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        continue

    for i, item in enumerate(metadata):

        raw_predictions.append(
            {
                "subject_id": item["subject_id"],
                "pred": vertices_batch[i].astype(np.float32),
                "anchors": anchors_batch[i].astype(np.float32),
                "coarse": coarse_batch[i].astype(np.float32),
                "delta": delta_batch[i].astype(np.float32),
                "gt": item["gt"],
                "gt_faces": item["gt_faces"],
                "center": item["center"],
                "scale": item["scale"],
                "mask_path": Path(item["mask_path"]).relative_to(DATA_ROOT).as_posix(),
                "gt_path": Path(item["gt_path"]).relative_to(GT_ROOT).as_posix(),
                "mask": item["mask"]
            }
        )

    del (
        image_batch,
        anchors_t,
        coarse_t,
        delta_t,
        vertices_t
    )

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if len(raw_predictions) != NUM_SUBJECTS:

    raise RuntimeError(
        f"Successful inference: {len(raw_predictions)} "
        f"out of {NUM_SUBJECTS}. "
        "Check failures.json after inspecting the recorded errors."
    )


raw_lookup = {
    item["subject_id"]: item
    for item in raw_predictions
}


# ============================================================
# 16. CALIBRATE COORDINATE TRANSFORM ON 10 SUBJECTS ONLY
# ============================================================

print("\n" + "=" * 90)
print("COORDINATE CALIBRATION — FIRST 10 SUBJECTS")
print("=" * 90)

calibration_predictions = [
    raw_lookup[sid]
    for sid in calibration_ids
]

calibration_scores = []

for transform_index, transform in enumerate(
    tqdm(
        axis_transforms,
        desc="Testing 48 coordinate transforms"
    )
):

    subject_scores = []

    for item in calibration_predictions:

        transformed_anchors = apply_axis_transform(
            item["anchors"],
            transform
        )

        gt_anchors = item["gt"][
            anchor_indices
        ]

        subject_scores.append(
            pve(
                transformed_anchors,
                gt_anchors
            )
        )

    calibration_scores.append(
        {
            "transform_index": transform_index,
            "permutation": transform["permutation"],
            "signs": transform["signs"],
            "mean_anchor_mpjpe": float(
                np.mean(subject_scores)
            ),
            "std_anchor_mpjpe": float(
                np.std(subject_scores)
            )
        }
    )


best_calibration = min(
    calibration_scores,
    key=lambda x: x["mean_anchor_mpjpe"]
)

best_transform = {
    "permutation": best_calibration["permutation"],
    "signs": best_calibration["signs"]
}

print("\nSelected coordinate transform:")
print("Permutation:", best_transform["permutation"])
print("Signs:", best_transform["signs"])
print(
    "Calibration anchor MPJPE:",
    f"{best_calibration['mean_anchor_mpjpe']:.6f}"
)

calibration_path = (
    OUTPUT_ROOT
    / "coordinate_calibration_10_subjects.json"
)

calibration_path.write_text(
    json.dumps(
        {
            "calibration_subject_ids": calibration_ids,
            "number_of_candidate_transforms": 48,
            "selected_transform": best_transform,
            "selected_transform_index": best_calibration["transform_index"],
            "calibration_anchor_mpjpe": best_calibration["mean_anchor_mpjpe"],
            "calibration_anchor_mpjpe_std": best_calibration["std_anchor_mpjpe"],
            "all_candidate_scores": calibration_scores
        },
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ============================================================
# 17. APPLY FROZEN TRANSFORM AND EVALUATE
# ============================================================

results = []

for item in tqdm(
    raw_predictions,
    desc="Final coordinate-corrected evaluation"
):

    try:

        subject_id = item["subject_id"]

        split = (
            "calibration"
            if subject_id in calibration_ids
            else "independent_test"
        )

        pred = apply_axis_transform(
            item["pred"],
            best_transform
        )

        anchors = apply_axis_transform(
            item["anchors"],
            best_transform
        )

        coarse = apply_axis_transform(
            item["coarse"],
            best_transform
        )

        delta = apply_axis_transform(
            item["delta"],
            best_transform
        )

        gt = item["gt"]

        pred_faces = reference_faces
        gt_faces = item["gt_faces"]

        pa_pred = similarity_align(
            pred,
            gt
        )

        row = {
            "subject_id": subject_id,
            "split": split,

            "pve": pve(
                pred,
                gt
            ),

            "pa_pve": pve(
                pa_pred,
                gt
            ),

            "chamfer": chamfer(
                pred,
                gt,
                pred_faces,
                gt_faces,
                SEED + selected_ids.index(subject_id)
            ),

            "pa_chamfer": chamfer(
                pa_pred,
                gt,
                pred_faces,
                gt_faces,
                SEED + 10000 + selected_ids.index(subject_id)
            ),

            "edge_error": edge_error(
                pred,
                gt,
                mesh_edges
            ),

            "anchor_mpjpe": pve(
                anchors,
                gt[anchor_indices]
            ),

            "decoder_anchor_consistency": pve(
                pred[anchor_indices],
                anchors
            ),

            "normal_consistency": normal_consistency(
                pred,
                gt,
                pred_faces,
                gt_faces
            ),

            "pa_normal_consistency": normal_consistency(
                pa_pred,
                gt,
                pred_faces,
                gt_faces
            ),

            "graph_delta_mean": float(
                np.linalg.norm(
                    0.1 * delta,
                    axis=1
                ).mean()
            ),

            "foreground_ratio": float(
                (item["mask"] > 127).mean()
            ),

            "gt_scale": float(
                item["scale"]
            )
        }

        results.append(row)

        if SAVE_ALL_PREDICTIONS:

            np.savez_compressed(
                pred_dir / f"{subject_id}_prediction.npz",

                subject_id=np.asarray(subject_id),

                pred_vertices=pred,

                pred_vertices_pa=pa_pred,

                pred_anchors=anchors,

                coarse_anchors=coarse,

                graph_deltas=delta,

                gt_vertices=gt,

                gt_anchors=gt[anchor_indices],

                pred_faces=pred_faces,

                gt_faces=gt_faces,

                anchor_indices=anchor_indices,

                normalization_center=item["center"],

                normalization_scale=np.asarray(
                    item["scale"]
                ),

                mask_path=np.asarray(
                    item["mask_path"]
                ),

                gt_mesh_path=np.asarray(
                    item["gt_path"]
                ),

                coordinate_permutation=np.asarray(
                    best_transform["permutation"]
                ),

                coordinate_signs=np.asarray(
                    best_transform["signs"]
                )
            )

        print(
            f"{subject_id} | {split} | "
            f"PVE={row['pve']:.6f} | "
            f"PA-PVE={row['pa_pve']:.6f} | "
            f"Chamfer={row['chamfer']:.6f} | "
            f"Anchor={row['anchor_mpjpe']:.6f}"
        )

    except Exception as exc:

        failures.append(
            {
                "subject_id": item["subject_id"],
                "stage": "metrics",
                "error": sanitize_error(exc)
            }
        )


# ============================================================
# 18. SUMMARIZE METRICS
# ============================================================

metric_names = [
    "pve",
    "pa_pve",
    "chamfer",
    "pa_chamfer",
    "edge_error",
    "anchor_mpjpe",
    "decoder_anchor_consistency",
    "normal_consistency",
    "pa_normal_consistency",
    "graph_delta_mean",
    "foreground_ratio"
]


def summarize(rows, key):

    values = np.asarray(
        [
            row[key]
            for row in rows
        ],
        dtype=np.float64
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:

        return {
            "count": 0,
            "mean": None,
            "std": None,
            "median": None,
            "min": None,
            "max": None
        }

    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max())
    }


calibration_results = [
    row for row in results
    if row["split"] == "calibration"
]

test_results = [
    row for row in results
    if row["split"] == "independent_test"
]


summary = {

    "protocol": {

        "training_dataset": "THuman2.1",

        "external_dataset": "2K2K",

        "input": "single silhouette",

        "fine_tuning_on_2k2k": False,

        "requested_subjects": NUM_SUBJECTS,

        "successful_subjects": len(results),

        "calibration_subjects": len(calibration_results),

        "independent_test_subjects": len(test_results),

        "failed_subjects": len(failures),

        "calibration_protocol": (
            "48 signed axis permutations selected "
            "using anchor MPJPE on the first 10 subjects"
        ),

        "test_protocol": (
            "The selected coordinate transform is frozen "
            "and applied to the remaining 90 subjects"
        ),

        "normalization": (
            "Mean centering and maximum radial distance"
        ),

        "input_preprocessing": (
            "Grayscale, bilinear resize 224x224, divide by 255, "
            "repeat 3 channels, no ImageNet normalization"
        ),

        "view_index": VIEW_INDEX,

        "chamfer_surface_points": CHAMFER_POINTS
    },

    "checkpoints": {

        "v3": V3_CKPT.name,

        "v3_epoch": v3_checkpoint.get("epoch"),

        "v6a": V6_CKPT.name,

        "v6a_epoch": v6_checkpoint.get("epoch")
    },

    "coordinate_calibration": {

        "calibration_subject_ids": calibration_ids,

        "independent_test_subject_ids": test_ids,

        "selected_transform": best_transform,

        "selected_calibration_anchor_mpjpe": (
            best_calibration["mean_anchor_mpjpe"]
        )
    },

    "all_100_subjects": {
        key: summarize(results, key)
        for key in metric_names
    },

    "calibration_10_subjects": {
        key: summarize(calibration_results, key)
        for key in metric_names
    },

    "independent_test_90_subjects": {
        key: summarize(test_results, key)
        for key in metric_names
    },

    "failures": failures
}


# ============================================================
# 19. SAVE CSV AND JSON
# ============================================================

csv_path = (
    OUTPUT_ROOT
    / "2k2k_external_results_100_new_models.csv"
)

json_path = (
    OUTPUT_ROOT
    / "2k2k_external_summary_100_new_models.json"
)

failure_path = (
    OUTPUT_ROOT
    / "failures.json"
)


if results:

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)


json_path.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


failure_path.write_text(
    json.dumps(
        failures,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ============================================================
# 20. SAVE BEST / MEDIAN / WORST QUALITATIVE MESHES
# ============================================================

if SAVE_QUALITATIVE_MESHES and results:

    ranked = sorted(
        results,
        key=lambda x: x["pve"]
    )

    chosen = {

        "best": ranked[0],

        "median": ranked[
            len(ranked) // 2
        ],

        "worst": ranked[-1]
    }

    for label, row in chosen.items():

        subject_id = row["subject_id"]

        npz_path = (
            pred_dir
            / f"{subject_id}_prediction.npz"
        )

        with np.load(
            npz_path,
            allow_pickle=False
        ) as data:

            case_dir = (
                OUTPUT_ROOT
                / "qualitative_meshes"
                / f"{label}_{subject_id}"
            )

            case_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            save_ply(
                case_dir / "prediction.ply",
                data["pred_vertices"],
                data["pred_faces"]
            )

            save_ply(
                case_dir / "prediction_pa_aligned.ply",
                data["pred_vertices_pa"],
                data["pred_faces"]
            )

            save_ply(
                case_dir / "ground_truth.ply",
                data["gt_vertices"],
                data["gt_faces"]
            )

            (case_dir / "metrics.json").write_text(
                json.dumps(
                    row,
                    indent=2,
                    ensure_ascii=False
                ),
                encoding="utf-8"
            )


# ============================================================
# 21. FINAL REPORT
# ============================================================

print("\n" + "=" * 90)
print("FINAL 2K2K EXTERNAL EVALUATION")
print("=" * 90)

print("Successful subjects:", len(results))
print("Calibration subjects:", len(calibration_results))
print("Independent test subjects:", len(test_results))
print("Failed subjects:", len(failures))

print("\nSelected coordinate transform:")
print("Permutation:", best_transform["permutation"])
print("Signs:", best_transform["signs"])

print("\nCalibration results — 10 subjects")

for key in metric_names:

    s = summary["calibration_10_subjects"][key]

    if s["mean"] is not None:

        print(
            f"{key:32s}: "
            f"{s['mean']:.6f} ± {s['std']:.6f} "
            f"(n={s['count']})"
        )


print("\nIndependent test results — 90 subjects")

for key in metric_names:

    s = summary["independent_test_90_subjects"][key]

    if s["mean"] is not None:

        print(
            f"{key:32s}: "
            f"{s['mean']:.6f} ± {s['std']:.6f} "
            f"(n={s['count']})"
        )


print("\nAll 100 subjects")

for key in metric_names:

    s = summary["all_100_subjects"][key]

    if s["mean"] is not None:

        print(
            f"{key:32s}: "
            f"{s['mean']:.6f} ± {s['std']:.6f} "
            f"(n={s['count']})"
        )


print("\nSaved files:")
print("CSV:", csv_path)
print("JSON:", json_path)
print("Calibration:", calibration_path)
print("Failures:", failure_path)
print("Predictions:", pred_dir)
print(
    "Qualitative:",
    OUTPUT_ROOT / "qualitative_meshes"
)

print("=" * 90)
print("EVALUATION FINISHED")
print("=" * 90)
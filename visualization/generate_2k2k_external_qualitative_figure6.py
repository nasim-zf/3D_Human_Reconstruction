import json
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import trimesh

from PIL import Image
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# Paths are repository-relative by default and can be overridden with
# environment variables when running the script on another machine.
RESULT_ROOT = Path(os.environ.get(
    "RESULT_ROOT",
    str(Path("results") / "cross_dataset" / "2k2k_coordinate_fixed")
))
RESULT_JSON = RESULT_ROOT / "2k2k_coordinate_corrected_results.json"
PREDICTION_DIR = RESULT_ROOT / "predictions"

OUTPUT_DIR = Path(os.environ.get(
    "OUTPUT_DIR",
    str(Path("outputs") / "figures_journal_final")
))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIGURE_PNG = OUTPUT_DIR / "Figure_6_External_2K2K_Qualitative_600dpi.png"
FIGURE_PDF = OUTPUT_DIR / "Figure_6_External_2K2K_Qualitative.pdf"

MASK_ROOT = Path(os.environ.get(
    "MASK_ROOT",
    str(Path("data") / "2k2k_rendered_external_eval")
))

REFERENCE_MESH = Path(os.environ.get(
    "REFERENCE_MESH",
    str(Path("data") / "meshes" / "smplx" / "0545" / "mesh_smplx.obj")
))

MAX_FACES = 18000

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.titleweight": "bold"
})


def load_json():
    with open(RESULT_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def load_record(npz_path):
    with np.load(npz_path, allow_pickle=True) as data:
        record = {key: data[key] for key in data.files}

    sid = str(record["subject_id"].item())
    pred = np.asarray(record["pred_vertices"], dtype=np.float64)
    gt = np.asarray(record["gt_vertices"], dtype=np.float64)

    if pred.shape != gt.shape or pred.ndim != 2 or pred.shape[1] != 3:
        raise ValueError(f"Invalid mesh arrays for subject {sid}")

    pve = float(np.mean(np.linalg.norm(pred - gt, axis=1)))

    mask_path = Path(str(record["mask_path"].item()))

    if not mask_path.exists():
        mask_path = MASK_ROOT / sid / "views" / "view_000_mask.png"

    return {
        "subject_id": sid,
        "pred": pred,
        "gt": gt,
        "pve": pve,
        "mask_path": mask_path
    }


def mask_quality(mask_path):
    if not mask_path.exists():
        return None

    mask = np.asarray(Image.open(mask_path).convert("L"))

    foreground = mask > 127
    h, w = foreground.shape

    ys, xs = np.where(foreground)

    if len(xs) == 0:
        return None

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()

    bbox_w = x1 - x0 + 1
    bbox_h = y1 - y0 + 1

    aspect = bbox_h / max(bbox_w, 1)
    occupancy = float(foreground.mean())

    margin_x = max(2, int(0.01 * w))
    margin_y = max(2, int(0.01 * h))

    touches_border = (
        x0 <= margin_x or
        y0 <= margin_y or
        x1 >= w - 1 - margin_x or
        y1 >= h - 1 - margin_y
    )

    if not (0.25 <= aspect <= 4.5):
        return None

    if not (0.015 <= occupancy <= 0.80):
        return None

    if touches_border:
        return None

    aspect_score = np.exp(
        -abs(np.log(max(aspect, 1e-8) / 2.2))
    )

    occupancy_score = np.exp(
        -abs(np.log(max(occupancy, 1e-8) / 0.22))
    )

    quality_score = (
        0.5 * aspect_score +
        0.5 * occupancy_score
    )

    return {
        "mask": mask,
        "aspect": float(aspect),
        "occupancy": occupancy,
        "quality": float(quality_score)
    }


def select_three_records(records):
    eligible = []

    for record in records:
        quality = mask_quality(record["mask_path"])

        if quality is None:
            continue

        record["mask_info"] = quality
        eligible.append(record)

    if len(eligible) < 3:
        raise RuntimeError(
            f"Only {len(eligible)} subjects passed silhouette screening."
        )

    eligible.sort(key=lambda x: x["pve"])

    best = eligible[0]

    median_target = float(
        np.median([x["pve"] for x in eligible])
    )

    median = min(
        eligible,
        key=lambda x: abs(x["pve"] - median_target)
    )

    excluded_ids = {
        best["subject_id"],
        median["subject_id"]
    }

    remaining = [
        x for x in eligible
        if x["subject_id"] not in excluded_ids
    ]

    worst = max(
        remaining,
        key=lambda x: x["pve"]
    )

    selected = [best, median, worst]

    if len({x["subject_id"] for x in selected}) != 3:
        raise RuntimeError("Duplicate subjects were selected.")

    return selected, len(eligible)


def load_reference_faces():
    if not REFERENCE_MESH.exists():
        raise FileNotFoundError(
            f"Reference mesh not found: {REFERENCE_MESH}"
        )

    mesh = trimesh.load(
        REFERENCE_MESH,
        process=False
    )

    return np.asarray(mesh.faces, dtype=np.int64)


def normalize_for_display(vertices):
    vertices = np.asarray(vertices, dtype=np.float64)
    return vertices - vertices.mean(axis=0)


def mesh_faces_for_display(vertices, faces):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)

    if len(faces) > MAX_FACES:
        rng = np.random.default_rng(42)
        indices = np.sort(
            rng.choice(
                len(faces),
                size=MAX_FACES,
                replace=False
            )
        )
        faces = faces[indices]

    return vertices, faces


def set_3d_limits(ax, vertices):
    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)

    center = (mins + maxs) / 2
    radius = max(
        float((maxs - mins).max() / 2),
        1e-6
    )

    ax.set_xlim(
        center[0] - radius,
        center[0] + radius
    )
    ax.set_ylim(
        center[1] - radius,
        center[1] + radius
    )
    ax.set_zlim(
        center[2] - radius,
        center[2] + radius
    )

    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()


def add_mesh(ax, vertices, faces, view="front"):
    vertices = normalize_for_display(vertices)
    vertices, faces = mesh_faces_for_display(
        vertices,
        faces
    )

    collection = Poly3DCollection(
        vertices[faces],
        linewidths=0.015,
        alpha=1.0
    )

    ax.add_collection3d(collection)
    set_3d_limits(ax, vertices)

    if view == "front":
        ax.view_init(elev=0, azim=-90)
    else:
        ax.view_init(elev=0, azim=0)


def add_error_mesh(ax, pred, gt, faces):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)

    errors = np.linalg.norm(
        pred - gt,
        axis=1
    )

    vertices = normalize_for_display(pred)
    vertices, display_faces = mesh_faces_for_display(
        vertices,
        faces
    )

    face_errors = errors[display_faces].mean(axis=1)

    collection = Poly3DCollection(
        vertices[display_faces],
        array=face_errors,
        cmap="magma",
        linewidths=0
    )

    vmax = max(
        float(np.percentile(errors, 95)),
        1e-6
    )

    collection.set_clim(0, vmax)

    ax.add_collection3d(collection)
    set_3d_limits(ax, vertices)
    ax.view_init(elev=0, azim=-90)

    return collection


def create_figure(selected, faces, eligible_count):
    fig = plt.figure(figsize=(15, 8.2))

    grid = fig.add_gridspec(
        nrows=3,
        ncols=5,
        left=0.035,
        right=0.925,
        bottom=0.105,
        top=0.835,
        wspace=0.08,
        hspace=0.22
    )

    column_titles = [
        "Input silhouette",
        "Ground truth",
        "Reconstruction",
        "Side view",
        "Vertex error"
    ]

    for col, title in enumerate(column_titles):
        ax = fig.add_subplot(grid[0, col])
        ax.set_title(
            title,
            fontsize=10,
            fontweight="bold",
            pad=9
        )
        ax.set_axis_off()

    error_collection = None

    for row, record in enumerate(selected):
        sid = record["subject_id"]
        mask = record["mask_info"]["mask"]

        mask_ax = fig.add_subplot(grid[row, 0])

        mask_ax.imshow(
            mask,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        mask_ax.set_title(
            f"Subject {sid} | PVE: {record['pve']:.4f}",
            fontsize=8.5,
            pad=5
        )

        mask_ax.axis("off")

        gt_ax = fig.add_subplot(
            grid[row, 1],
            projection="3d"
        )

        add_mesh(
            gt_ax,
            record["gt"],
            faces,
            view="front"
        )

        pred_ax = fig.add_subplot(
            grid[row, 2],
            projection="3d"
        )

        add_mesh(
            pred_ax,
            record["pred"],
            faces,
            view="front"
        )

        side_ax = fig.add_subplot(
            grid[row, 3],
            projection="3d"
        )

        add_mesh(
            side_ax,
            record["pred"],
            faces,
            view="side"
        )

        error_ax = fig.add_subplot(
            grid[row, 4],
            projection="3d"
        )

        error_collection = add_error_mesh(
            error_ax,
            record["pred"],
            record["gt"],
            faces
        )

    colorbar_ax = fig.add_axes(
        [0.945, 0.245, 0.012, 0.46]
    )

    colorbar = fig.colorbar(
        error_collection,
        cax=colorbar_ax
    )

    colorbar.set_label(
        "Vertex error (normalized units)",
        fontsize=8.5,
        labelpad=8
    )

    colorbar.ax.tick_params(
        labelsize=8
    )

    fig.suptitle(
        "Qualitative Evaluation on the Independent 2K2K Test Set",
        fontsize=13,
        fontweight="bold",
        y=0.965
    )

    fig.text(
        0.5,
        0.035,
        (
            f"Representative subjects selected from {eligible_count} "
            f"independent test subjects after silhouette-quality screening. "
            f"Coordinate correction was determined using the separate "
            f"calibration subset."
        ),
        ha="center",
        va="center",
        fontsize=7.5
    )

    fig.savefig(
        FIGURE_PNG,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.15,
        facecolor="white"
    )

    fig.savefig(
        FIGURE_PDF,
        bbox_inches="tight",
        pad_inches=0.15,
        facecolor="white"
    )

    plt.show()
    plt.close(fig)


def main():
    metadata = load_json()

    independent_ids = set(
        str(x)
        for x in metadata["independent_test_subject_ids"]
    )

    records = []

    for npz_path in sorted(
        PREDICTION_DIR.glob("*.npz")
    ):
        record = load_record(npz_path)

        if record["subject_id"] in independent_ids:
            records.append(record)

    if not records:
        raise RuntimeError(
            "No independent-test prediction files found."
        )

    if len(records) != len(independent_ids):
        print(
            "Warning: prediction count differs from independent test IDs:",
            len(records),
            len(independent_ids)
        )

    selected, eligible_count = select_three_records(
        records
    )

    faces = load_reference_faces()

    print("\nSelected external test subjects")
    print("-" * 70)

    labels = [
        "Best eligible",
        "Median eligible",
        "Worst eligible"
    ]

    for label, record in zip(labels, selected):
        info = record["mask_info"]

        print(
            f"{label:18s} | "
            f"ID: {record['subject_id']:>6s} | "
            f"PVE: {record['pve']:.6f} | "
            f"Aspect: {info['aspect']:.3f} | "
            f"Occupancy: {info['occupancy']:.4f}"
        )

    print("-" * 70)
    print("Independent test subjects:", len(records))
    print("Subjects passing silhouette screening:", eligible_count)

    create_figure(
        selected,
        faces,
        eligible_count
    )

    print("\nSaved files:")
    print(FIGURE_PNG)
    print(FIGURE_PDF)


if __name__ == "__main__":
    main()

import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

CHECKPOINT_PATH = os.environ.get(
    "CHECKPOINT_PATH",
    os.path.join("checkpoints", "best_model_v3_silhouette.pth")
)
OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    os.path.join("outputs", "structural_v3_silhouette", "test_evaluation")
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

test_dataset = SilhouetteAnchorDataset(test_ids)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    drop_last=False
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = SilhouetteV3().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

results = []

with torch.no_grad():
    for images, targets, subject_ids in tqdm(test_loader):

        images = images.to(DEVICE)
        targets = targets.to(DEVICE)

        predictions, coarse, delta = model(
            images,
            adjacency_tensor
        )

        distances = torch.cdist(predictions, targets, p=2)

        per_sample_mpjpe = torch.norm(
            predictions - targets,
            dim=-1
        ).mean(dim=1)

        per_sample_chamfer = (
            distances.min(dim=2)[0].mean(dim=1) +
            distances.min(dim=1)[0].mean(dim=1)
        )

        pred_lap = (
            torch.einsum("ij,bjc->bic", adjacency_tensor, predictions)
            - predictions
        )

        target_lap = (
            torch.einsum("ij,bjc->bic", adjacency_tensor, targets)
            - targets
        )

        per_sample_lap = (
            pred_lap - target_lap
        ).abs().mean(dim=(1, 2))

        pred_edges = (
            predictions[:, edge_index_tensor[:, 0]]
            - predictions[:, edge_index_tensor[:, 1]]
        )

        target_edges = (
            targets[:, edge_index_tensor[:, 0]]
            - targets[:, edge_index_tensor[:, 1]]
        )

        pred_lengths = torch.norm(pred_edges, dim=-1)
        target_lengths = torch.norm(target_edges, dim=-1)

        per_sample_edge = (
            pred_lengths - target_lengths
        ).abs().mean(dim=1)

        for i, sid in enumerate(subject_ids):
            results.append({
                "subject_id": str(sid),
                "mpjpe": float(per_sample_mpjpe[i].item()),
                "chamfer": float(per_sample_chamfer[i].item()),
                "laplacian": float(per_sample_lap[i].item()),
                "edge_error": float(per_sample_edge[i].item())
            })

metric_names = [
    "mpjpe",
    "chamfer",
    "laplacian",
    "edge_error"
]

summary = {}

for metric in metric_names:
    values = np.array(
        [item[metric] for item in results],
        dtype=np.float64
    )

    summary[metric] = {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max())
    }

print("Checkpoint epoch:", checkpoint["epoch"])
print("Test samples:", len(results))
print("\nTEST RESULTS")

for metric, values in summary.items():
    print(
        f"{metric}: "
        f"{values['mean']:.6f} ± {values['std']:.6f}"
    )

output = {
    "checkpoint_epoch": int(checkpoint["epoch"]),
    "checkpoint_val_loss": float(checkpoint["best_val_loss"]),
    "input_type": "silhouette",
    "test_samples": len(results),
    "summary": summary,
    "per_sample_results": results
}

with open(
    os.path.join(OUTPUT_DIR, "v3_silhouette_test_results.json"),
    "w"
) as f:
    json.dump(output, f, indent=2)

print("\nSaved:")
print(os.path.join(OUTPUT_DIR, "v3_silhouette_test_results.json"))

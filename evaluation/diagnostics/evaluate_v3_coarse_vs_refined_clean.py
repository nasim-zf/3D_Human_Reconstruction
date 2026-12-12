import os
import json
import numpy as np
import torch
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

metrics = {
    "coarse_mpjpe": [],
    "refined_mpjpe": []
}

v3_model.eval()

with torch.no_grad():
    for batch in tqdm(test_loader, desc="V3 Diagnostic Evaluation"):
        images = batch["image"].to(DEVICE)
        gt_anchors = batch["gt_anchors"].to(DEVICE)

        pred_anchors, coarse, delta = v3_model(images, A)

        coarse_error = torch.norm(
            coarse - gt_anchors, dim=-1
        ).mean(dim=1)

        refined_error = torch.norm(
            pred_anchors - gt_anchors, dim=-1
        ).mean(dim=1)

        metrics["coarse_mpjpe"].extend(
            coarse_error.cpu().numpy().tolist()
        )

        metrics["refined_mpjpe"].extend(
            refined_error.cpu().numpy().tolist()
        )

print("\n" + "=" * 60)
print("V3 DIAGNOSTIC RESULTS")
print("=" * 60)

for key, values in metrics.items():
    print(
        f"{key}: "
        f"{np.mean(values):.6f} ± {np.std(values):.6f}"
    )

print("Number of samples:", len(metrics["refined_mpjpe"]))

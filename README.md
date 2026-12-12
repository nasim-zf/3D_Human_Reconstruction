# Silhouette-based 3D Human Network Reconstruction via Topology-aware Graph Residual Refinement

## Overview

This repository contains the source code and evaluation scripts associated with the research study:

**Silhouette-based 3D Human Network Reconstruction via Topology-aware Graph Residual Refinement**

The project investigates a silhouette-based framework for 3D human mesh reconstruction using a two-stage architecture that combines coarse structural prediction with topology-aware refinement and dense mesh reconstruction.

The proposed framework consists of two main stages:

1. **V3: Silhouette-to-Anchor Reconstruction**

   A ResNet50-based network predicts 512 anchor vertices from input human silhouettes. A topology-aware graph residual refinement module is used to improve the structural consistency of the predicted representation.

2. **V6-A: Anchor-to-Mesh Reconstruction**

   A second-stage network maps the predicted 512 anchor vertices to a dense 3D human mesh containing 10,475 vertices.

The repository also includes evaluation scripts, ablation experiments, baseline comparisons, external dataset evaluation, statistical analyses, and visualization utilities.

## Main Components

The repository includes the following components:

- Silhouette-based 3D human reconstruction (V3).
- Topology-aware graph residual refinement.
- Anchor-to-mesh reconstruction (V6-A).
- End-to-end evaluation of the V3 and V6-A pipeline.
- No-Graph ablation study.
- Direct dense regression baseline.
- Paired statistical comparisons.
- External evaluation using 2K2K data.
- Regional PVE analysis.
- Qualitative and quantitative visualization scripts.

## Repository Structure

```text
3D_Human_Reconstruction/
│
├── README.md
├── requirements.txt
├── LICENSE
├── CITATION.cff
├── .gitignore
│
├── src/
│   └── training/
│       ├── train_silhouette_v3.py
│       └── train_anchor_to_mesh_v6a.py
│
├── evaluation/
│   │
│   ├── ablation_studies/
│   │   ├── direct_dense/
│   │   │   └── train_direct_dense_regression_baseline_clean.py
│   │   │
│   │   └── no_graph/
│   │       ├── train_and_evaluate_no_graph_ablation_clean.py
│   │       └── paired_statistics_graph_vs_no_graph_clean.py
│   │
│   ├── cross_dataset/
│   │   ├── evaluate_2k2k_coordinate_corrected_external_clean.py
│   │   ├── evaluate_2k2k_external_coordinate_calibration_clean.py
│   │   └── regional_analysis/
│   │       └── analyze_2k2k_regional_pve_table4_clean.py
│   │
│   ├── diagnostics/
│   │   ├── evaluate_v3_coarse_vs_refined_clean.py
│   │   └── inspect_old_new_v3_v6a_results_clean.py
│   │
│   ├── end_to_end/
│   │   └── evaluate_end_to_end_v3_v6a_clean.py
│   │
│   ├── statistical_analysis/
│   │   └── paired_statistics_graph_nograph_vs_direct_dense_clean.py
│   │
│   └── test/
│       └── evaluate_silhouette_v3_test.py
│
└── visualization/
    ├── generate_2k2k_external_qualitative_figure6.py
    ├── generate_end_to_end_visuals_and_meshes_clean.py
    └── publication_quantitative_figures_validation_clean.py
```

## Installation

### Requirements

- Python 3.10 or 3.11
- PyTorch
- torchvision
- NumPy
- SciPy
- Trimesh
- Matplotlib
- Pandas
- Pillow
- tqdm

Install the required packages using:

```bash
pip install -r requirements.txt
```

**Note:** PyTorch and torchvision versions should be compatible with the installed operating system, Python version, and CUDA environment.

## Data and Model Requirements

The scripts require the appropriate input data, reference meshes, model checkpoints, and supporting files.

Depending on the experiment, these may include:

- Human silhouette images.
- Ground-truth 3D human meshes.
- SMPL-X-compatible mesh topology and vertex correspondence.
- Anchor vertex indices (512 anchors).
- Reference mesh and topology information.
- Trained model checkpoints.
- Dataset split information.
- External evaluation data from the 2K2K dataset.

Datasets, pretrained models, and third-party assets are not included in this repository.

Users must obtain these resources from their respective official sources and comply with the applicable licenses and usage restrictions.

## Experimental Pipeline

The general experimental workflow is:

1. Train the V3 silhouette-to-anchor reconstruction model.
2. Train the V6-A anchor-to-mesh reconstruction model.
3. Evaluate the V3 model on the test split.
4. Evaluate the complete V3 + V6-A reconstruction pipeline.
5. Perform diagnostic comparisons between coarse and refined predictions.
6. Conduct the No-Graph ablation experiment.
7. Train and evaluate the direct dense regression baseline.
8. Perform paired statistical comparisons.
9. Conduct external evaluation using 2K2K data.
10. Generate qualitative and quantitative visualizations.

The execution order may depend on the availability of trained checkpoints and the corresponding dataset files.

## Running the Code

Run the scripts from the repository root directory.

For example:

```bash
python src/training/train_silhouette_v3.py
```

To train the anchor-to-mesh model:

```bash
python src/training/train_anchor_to_mesh_v6a.py
```

Evaluation and analysis scripts can be executed using their respective paths.

Before running an experiment, verify that the dataset paths, checkpoint locations, and required configuration values are correctly specified for the local environment.

The scripts may require previously trained checkpoints and intermediate outputs generated by earlier stages of the pipeline.

## Evaluation and Metrics

The repository includes scripts for quantitative evaluation, diagnostic analysis, statistical comparisons, and external dataset assessment.

The reported evaluation procedures include:

- Per-vertex error (PVE).
- Chamfer distance.
- Mesh edge error.
- Anchor reconstruction error (512-anchor mean Euclidean error).
- Laplacian-based geometric consistency analysis.
- Paired statistical comparisons.
- Regional PVE analysis.
- External coordinate calibration and evaluation.

**Metric interpretation:** The reconstructed meshes are evaluated using the coordinate normalization procedure implemented in the experimental pipeline. Unless metric-scale recovery is applied, the resulting geometric errors should be interpreted in normalized coordinate units rather than millimeters.

The term *anchor reconstruction error* refers to the mean Euclidean error over the 512 predicted anchor vertices and should not be interpreted as conventional skeletal-joint MPJPE.

## Reproducibility

To reproduce the reported experiments:

1. Obtain the required datasets and third-party model assets.
2. Prepare the required mesh topology and anchor correspondence files.
3. Configure the local dataset and checkpoint paths.
4. Use the appropriate training and evaluation scripts.
5. Follow the experimental workflow described above.
6. Apply consistent preprocessing, data splits, and evaluation settings when comparing methods.

For valid comparisons, the same data splits and preprocessing procedures should be used across the proposed model, ablation experiments, and baseline methods.

## Limitations

The reproducibility of the experiments depends on the availability of the corresponding datasets, reference meshes, topology information, and trained model checkpoints.

Third-party datasets and model assets are not redistributed with this repository.

Some evaluation scripts depend on intermediate predictions or checkpoints generated during earlier experimental stages.

## Citation

If you use this code in your research, please cite the associated research article and the archived software release.

The citation information will be updated when the final software release and DOI are available.

## License

The source code is distributed under the license specified in the `LICENSE` file.

Third-party datasets, pretrained models, and external assets remain subject to their respective licenses.

## Authors

- Nasim Zolfaghari
- Afshin Ebrahimi


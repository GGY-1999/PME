# Probabilistic Mesh Estimation (PME)

Original implementation of **Probabilistic Mesh Estimation (PME)**: probabilistic mesh rendering with per-vertex Gaussian distributions; the mesh is initialized from a dense point cloud via Screened Poisson and optimized directly.

[![Paper](https://img.shields.io/badge/paper-10.5281%2Fzenodo.24372069-blue)](https://doi.org/10.5281/zenodo.24372069)
[![Data](https://img.shields.io/badge/data-10.5281%2Fzenodo.24711249-2f9e44)](https://doi.org/10.5281/zenodo.24711249)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-PME-181717?logo=github)](https://github.com/GGY-1999/PME)
[![GitCode](https://img.shields.io/badge/GitCode-PME-FC6D26)](https://gitcode.com/ggy__/PME)

Available on [GitHub](https://github.com/GGY-1999/PME) and [GitCode](https://gitcode.com/ggy__/PME).

**English** | [简体中文](README_zh.md)

![Teaser](assets/teaser.png)

PME reconstructs a triangle mesh from multi-view images. Compared with hard-edge renderers (PME-nvdiffrast and PME-PyTorch3D), the probabilistic renderer produces fewer holes and cleaner normals.

## Overview

PME estimates a triangle mesh from a set of calibrated images. It starts from a dense point cloud recovered by MVSFormer++ and converts it into an initial mesh $\mathcal{M}_0=(\mathcal{V}_0,\mathcal{F}_0)$ with Screened Poisson reconstruction. Each vertex is modelled as a Gaussian distribution over its position, so the mesh is described by the mean positions $\boldsymbol{\mu}$ and the standard deviations $\boldsymbol{\sigma}$. At every optimization step, random samples are drawn from these distributions, each sample is rendered with hard edges, and their Monte Carlo average gives the expected image. The photometric loss between the expected image and the input image is back-propagated to $\boldsymbol{\mu}$, $\boldsymbol{\sigma}$ and the per-vertex spherical-harmonic colour coefficients $\boldsymbol{\gamma}$. Mesh maintenance (removal, subdivision and reconnection) runs inside the optimization loop, and the mean mesh $\mathcal{M}=(\mathcal{V},\mathcal{F})$ is the output. The probabilistic renderer is referred to as **PMR**; **PME** is the complete pipeline built on it.

![Pipeline](assets/pipeline.png)

## Repository layout

```
PME/
├── train.py                  # training entry point
├── eval.py                   # training (if needed) + evaluation entry point
├── model.py                  # trainable parameters, checkpointing, mesh initialization
├── PMEDataset/               # dataset readers (MVSFormer++ format, COLMAP format)
├── renderers/                # PMR, nvdiffrast and PyTorch3D renderers
├── color_modes/              # spherical harmonics / direction / MLP appearance
├── utils/                    # losses, mesh operations, voxel downsampling
├── setting/                  # JSON configuration files
├── scripts/                  # batch evaluation helper
├── submodules/
│   └── DiffProbabilisticRasterization/   # CUDA extension for probabilistic rasterization
├── assets/                   # figures used by the README
├── LICENSE
├── README.md
└── README_zh.md
```

## Installation

### Reference environment

| Component | Version used for development |
| :-- | :-- |
| OS | Ubuntu |
| Python | 3.12 |
| PyTorch | 2.12.1+cu132 |
| torchvision | 0.27.1+cu132 |
| CUDA toolkit | 13.2 |
| Open3D | CUDA-enabled build |
| GPU | NVIDIA RTX 3090 (24 GB) |

### Dependencies

```bash
conda create -n pme python=3.12 -y
conda activate pme

# PyTorch (adjust the CUDA suffix to your driver)
pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu132

# Core dependencies
pip install open3d numpy scipy opencv-python kornia numba tqdm nvidia-ml-py
pip install gsplat lpips
pip install visdom
```

`gsplat` is required by the default spherical-harmonic appearance model. `visdom` is optional and is used for live training logs.

### Optional baseline renderers

The nvdiffrast and PyTorch3D configurations need their respective packages; the PME renderer does not.

### Build the CUDA extension

The probabilistic rasterizer is a PyTorch CUDA extension. Build it once, after PyTorch is installed and with `nvcc` available:

```bash
pip install submodules/DiffProbabilisticRasterization --no-build-isolation
```

`--no-build-isolation` reuses the PyTorch and CUDA toolkit already installed in the environment.

## Data preparation

Download the dataset archive from the data record:

- **Data DOI:** [10.5281/zenodo.24711249](https://doi.org/10.5281/zenodo.24711249)
- The archive contains camera parameters, crop boxes and dense point clouds for 15 DTU scans and 14 BlendedMVS scenes.
- **Images are not redistributed.** The data record README is the single source of truth for licensing, scene naming and image sources.

### 1. Unpack the archive

Unzip `DTU.zip` and `BlendedMVS.zip` so that the scene folders end up under `data/PME/MVSFormerPP/`:

```
data/
└── PME/
    └── MVSFormerPP/
        ├── DTU/
        │   ├── scan24/
        │   │   ├── cams/            # 0000_cam.txt, 0001_cam.txt, ...
        │   │   ├── aabb_crop.json
        │   │   └── clean.ply
        │   ├── scan37/
        │   └── ...                  # 15 scans in total
        └── BlendedMVS/
            ├── Aerial Campus/
            │   ├── cams/            # 00000000_masked_cam.txt, ...
            │   ├── aabb_crop.json
            │   └── clean.ply
            └── ...                  # 14 scenes in total
```

### 2. Add the images

Create an `images/` folder inside each scene and place the images there. Pair an image with a camera file by its basename: strip `_cam.txt` from the camera file name, keep the rest, and use any image extension (`.png`, `.jpg`, `.jpeg`).

| Dataset | Camera file | Expected image | Source |
| :-- | :-- | :-- | :-- |
| DTU | `cams/0000_cam.txt` | `images/0000.png` | Foreground-masked images from the 2DGS preprocessed DTU release ([hbb1/2d-gaussian-splatting](https://github.com/hbb1/2d-gaussian-splatting)) |
| BlendedMVS | `cams/00000000_masked_cam.txt` | `images/00000000_masked.jpg` | Official low-resolution BlendedMVS data ([YoYo000/BlendedMVS](https://github.com/YoYo000/BlendedMVS)), `blended_images_masked/` |

DTU images are expected to carry an alpha channel: the loader reads alpha as the foreground mask. If an image has no alpha channel, the whole image is treated as foreground.

```
data/PME/MVSFormerPP/DTU/scan24/
├── cams/            # provided by the data record
├── images/          # added by you: 0000.png, 0008.png, ...
├── aabb_crop.json   # provided by the data record
└── clean.ply        # provided by the data record
```

### 3. Train/test split

The loader sorts the camera files by name and holds out every eighth view (`index % 8 == 0`) for evaluation, matching the protocol used in the paper. No additional split file is needed. Each config keeps the test ratio in its `test` field.

## Quick start

Run every command from the repository root; all paths inside the JSON configs are relative to it.

```bash
# 1) Minimal check: build the initial mesh and evaluate it
python eval.py setting/MVSFormerPP_init.json

# 2) Full pipeline: train and evaluate
python eval.py setting/MVSFormerPP_PMR.json

# 3) Training only
python train.py setting/MVSFormerPP_PMR.json
```

The minimal command performs the whole initialization path (point-cloud crop, voxel downsampling, Screened Poisson triangulation, hole filling) and then evaluates the initial mesh on the test views. It is the quickest way to confirm that the environment, the data layout and the CUDA extension are all correct.

| Step | Command |
| :-- | :-- |
| Minimal check | `python eval.py setting/MVSFormerPP_init.json` |
| Full pipeline | `python eval.py setting/MVSFormerPP_PMR.json` |
| Training only | `python train.py setting/MVSFormerPP_PMR.json` |

### Batch evaluation

To run all scenes in a dataset with one command, use the batch script from the repository root:

```bash
bash scripts/run_all_scenes.sh setting/MVSFormerPP_PMR.json output/MVSFormerPP_eval/DTU_PMR
```

The default data directory is `data/PME/MVSFormerPP/DTU`; pass a third argument for another dataset. Useful options include `--resume` to skip completed scenes, `--only <scene>` / `--start <scene>` to select scenes, and `--summary-only` to aggregate existing results only. Per-scene results go to `<output_base>/<scene>/<timestamp>/`; summary files are written to `<output_base>/`.

### Visdom

Visdom logging is optional. Training connects to a Visdom server automatically; no command-line flag is needed. Start the server before training:

```bash
python -m visdom.server
```

Open `http://localhost:8097`. When the server is running, the `progress` panel, `loss1` curve and the `combinedMax` / `combinedMin` comparison images are updated. If Visdom is not installed or the server is not running, training continues without logging.

### Evaluate an existing run

Set `"checkpoint"` in the config to the checkpoint path relative to the config's `output_path`, then run `eval.py`:

```json
"checkpoint": "20260101_120000/checkpoint_60.pth"
```

`eval.py` skips training and evaluates the checkpoint only if its epoch has reached the target `epoch` in the config; otherwise it resumes training from that checkpoint. With an empty `"checkpoint"`, it initializes a new run and trains from scratch.

## Configurations

All experiments use the JSON configs in `setting/`. `MVSFormerPP_PMR.json` is the main PME configuration; the other files change one factor (renderer, ablation, sampling, appearance or dataset) and are named accordingly.

Each config targets one scene. To run another scene, copy a config and edit `data_path` and `output_path`:

```bash
cp setting/MVSFormerPP_PMR.json setting/MVSFormerPP_PMR_scan37.json
# edit data_path -> data/PME/MVSFormerPP/DTU/scan37
# edit output_path -> output/MVSFormerPP_eval/DTU_PMR/scan37
python eval.py setting/MVSFormerPP_PMR_scan37.json
```

## License

The source code in this repository is released under the [MIT License](LICENSE).

The dataset is released separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with the following exceptions and attributions:

- DTU-derived content remains subject to the DTU dataset terms (citeware).
- The dense point clouds are derived outputs of [MVSFormer++](https://github.com/maybeLx/MVSFormerPlusPlus) (Apache-2.0). No MVSFormer++ source code is included in this repository.
- Third-party packages used by this code (PyTorch3D, nvdiffrast, gsplat, Open3D, and others) remain under their own licenses.

If you use the data, please cite the data DOI together with the original DTU and BlendedMVS papers.

## Citation

```bibtex
@misc{guo2026pme,
  title        = {Probabilistic Mesh Estimation},
  author       = {Guo, Guangyan and Cheng, Jianhua and Zhao, Guojing and
                  Bai, RunZe and Liu, Zhonghua and Zhu, Guanzhen},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24372069},
  url          = {https://doi.org/10.5281/zenodo.24372069}
}

@dataset{guo2026pmedata,
  title        = {PME Training Data: DTU and BlendedMVS Camera Parameters,
                  Crop Boxes, and Dense Point Clouds},
  author       = {Guo, Guangyan},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24711249},
  url          = {https://doi.org/10.5281/zenodo.24711249}
}
```

## Acknowledgements

This work builds on [MVSFormer++](https://github.com/maybeLx/MVSFormerPlusPlus) (Cao et al., ICLR 2024) for the dense point clouds, on the [DTU dataset](https://roboimagedata.compute.dtu.dk/) (Aanæs et al., IJCV 2016) and [BlendedMVS](https://github.com/YoYo000/BlendedMVS) (Yao et al., CVPR 2020), and on the [2DGS release](https://github.com/hbb1/2d-gaussian-splatting) (Huang et al., SIGGRAPH 2024) for the preprocessed DTU images. The baseline renderers use [nvdiffrast](https://github.com/NVlabs/nvdiffrast) and [PyTorch3D](https://github.com/facebookresearch/pytorch3d); spherical harmonics are evaluated with [gsplat](https://github.com/nerfstudio-project/gsplat).

## Disclaimer

This is research code, provided as is and without warranty of any kind. It is not intended for safety-critical or production use.

# 概率网格估计（PME）

**Probabilistic Mesh Estimation（PME）** 的原始实现：以逐顶点高斯分布进行概率化网格渲染；网格由稠密点云经 Screened Poisson 重建初始化，并在优化中直接更新网格本身。

[![论文](https://img.shields.io/badge/paper-10.5281%2Fzenodo.24372069-blue)](https://doi.org/10.5281/zenodo.24372069)
[![数据](https://img.shields.io/badge/data-10.5281%2Fzenodo.24711249-2f9e44)](https://doi.org/10.5281/zenodo.24711249)
[![许可证: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-PME-181717?logo=github)](https://github.com/GGY-1999/PME)
[![GitCode](https://img.shields.io/badge/GitCode-PME-FC6D26)](https://gitcode.com/ggy__/PME)

代码同时托管在 [GitHub](https://github.com/GGY-1999/PME) 和 [GitCode](https://gitcode.com/ggy__/PME)。

[English](README.md) | **简体中文**

![效果图](assets/teaser.png)

PME 从多视角图像重建三角网格。与硬边渲染器（PME-nvdiffrast 与 PME-PyTorch3D）相比，概率渲染器产生的孔洞更少、法线更干净。

## 方法概述

PME 从一组已标定的图像中估计三角网格。它先以 MVSFormer++ 恢复的稠密点云为起点，通过 Screened Poisson 重建得到初始网格 $\mathcal{M}_0=(\mathcal{V}_0,\mathcal{F}_0)$。每个顶点的位置被建模为一个高斯分布，因此网格由均值位置 $\boldsymbol{\mu}$ 与标准差 $\boldsymbol{\sigma}$ 描述。每个优化步从这些分布中抽取若干样本，每个样本都以硬边方式渲染，再以蒙特卡洛积分求平均得到期望图像。期望图像与输入图像之间的光度损失会反向传播到 $\boldsymbol{\mu}$、$\boldsymbol{\sigma}$ 以及逐顶点的球谐颜色系数 $\boldsymbol{\gamma}$。网格维护（删除、细分、重连）在优化循环内部执行，最终输出均值网格 $\mathcal{M}=(\mathcal{V},\mathcal{F})$。概率渲染器记为 **PMR**，**PME** 是建立在其上的完整流程。

![流程图](assets/pipeline.png)

## 仓库结构

```
PME/
├── train.py                  # 训练入口
├── eval.py                   # 训练（如需要）+ 评测入口
├── model.py                  # 可训练参数、检查点、网格初始化
├── PMEDataset/               # 数据读取（MVSFormer++ 格式、COLMAP 格式）
├── renderers/                # PMR、nvdiffrast、PyTorch3D 渲染器
├── color_modes/              # 球谐 / 方向 / MLP 外观模型
├── utils/                    # 损失、网格操作、体素下采样
├── setting/                  # JSON 配置文件
├── scripts/                  # 批量评测脚本
├── submodules/
│   └── DiffProbabilisticRasterization/   # 概率光栅化的 CUDA 扩展
├── assets/                   # README 使用的图片
├── LICENSE
├── README.md
└── README_zh.md
```

## 安装

### 参考环境

| 组件 | 开发所用版本 |
| :-- | :-- |
| 操作系统 | Ubuntu |
| Python | 3.12 |
| PyTorch | 2.12.1+cu132 |
| torchvision | 0.27.1+cu132 |
| CUDA Toolkit | 13.2 |
| Open3D | CUDA 版本（不限定版本） |
| 显卡 | NVIDIA RTX 3090（24 GB） |

### 依赖安装

```bash
conda create -n pme python=3.12 -y
conda activate pme

# PyTorch（CUDA 后缀按你的驱动调整）
pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu132

# 核心依赖
pip install open3d numpy scipy opencv-python kornia numba tqdm nvidia-ml-py
pip install gsplat lpips
pip install visdom
```

默认的球谐外观模型需要 `gsplat`。`visdom` 是可选项，用于训练时的实时日志。

### 可选的基线渲染器

nvdiffrast 与 PyTorch3D 配置需要各自对应的包；PME 渲染器本身不需要它们。

### 编译 CUDA 扩展

概率光栅化器是一个 PyTorch CUDA 扩展。请在安装好 PyTorch、且 `nvcc` 可用之后编译一次：

```bash
pip install submodules/DiffProbabilisticRasterization --no-build-isolation
```

`--no-build-isolation` 会复用环境里已经装好的 PyTorch 和 CUDA Toolkit。

## 数据准备

请从数据记录下载数据包：

- **数据 DOI**：[10.5281/zenodo.24711249](https://doi.org/10.5281/zenodo.24711249)
- 数据包包含 15 个 DTU scan 与 14 个 BlendedMVS 场景的相机参数、裁剪框和稠密点云。
- **数据包不包含图像。** 关于许可、场景命名和原始图像来源，以数据记录中的 README 为唯一依据。

### 1. 解压数据包

把 `DTU.zip` 和 `BlendedMVS.zip` 解压到 `data/PME/MVSFormerPP/` 下，使场景目录结构如下：

```
data/
└── PME/
    └── MVSFormerPP/
        ├── DTU/
        │   ├── scan24/
        │   │   ├── cams/            # 0000_cam.txt、0001_cam.txt、...
        │   │   ├── aabb_crop.json
        │   │   └── clean.ply
        │   ├── scan37/
        │   └── ...                  # 共 15 个 scan
        └── BlendedMVS/
            ├── Aerial Campus/
            │   ├── cams/            # 00000000_masked_cam.txt、...
            │   ├── aabb_crop.json
            │   └── clean.ply
            └── ...                  # 共 14 个场景
```

### 2. 放入图像

在每个场景目录下新建 `images/`，按文件名配对相机与图像：去掉相机文件名的 `_cam.txt` 后缀，保留其余部分，扩展名可以是 `.png`、`.jpg` 或 `.jpeg`。

| 数据集 | 相机文件 | 对应图像 | 来源 |
| :-- | :-- | :-- | :-- |
| DTU | `cams/0000_cam.txt` | `images/0000.png` | 2DGS 预处理版 DTU 的前景掩码图像（[hbb1/2d-gaussian-splatting](https://github.com/hbb1/2d-gaussian-splatting)） |
| BlendedMVS | `cams/00000000_masked_cam.txt` | `images/00000000_masked.jpg` | BlendedMVS 官方低分辨率数据（[YoYo000/BlendedMVS](https://github.com/YoYo000/BlendedMVS)）中的 `blended_images_masked/` |

DTU 图像应带有 alpha 通道：读取器会把 alpha 当作前景掩码。若图像没有 alpha 通道，则整幅图都被视为前景。

```
data/PME/MVSFormerPP/DTU/scan24/
├── cams/            # 数据包提供
├── images/          # 需要你添加：0000.png、0008.png、...
├── aabb_crop.json   # 数据包提供
└── clean.ply        # 数据包提供
```

### 3. 训练/测试划分

读取器会按文件名排序，把每第 8 个视角（`index % 8 == 0`）留作测试，与论文中的协议一致。不需要额外的划分文件；每个配置的 `test` 字段保存了测试比例。

## 快速开始

所有命令都在仓库根目录执行；JSON 配置中的路径均相对于该目录。

```bash
# 1) 最小检查：构建初始网格并评测
python eval.py setting/MVSFormerPP_init.json

# 2) 完整流程：训练后评测
python eval.py setting/MVSFormerPP_PMR.json

# 3) 只训练
python train.py setting/MVSFormerPP_PMR.json
```

最小检查会走完整个初始化流程（点云裁剪、体素下采样、Screened Poisson 三角化、补洞），然后在测试视角上评测初始网格。它是确认环境、数据布局和 CUDA 扩展是否正确的快捷方式。

| 步骤 | 命令 |
| :-- | :-- |
| 最小检查 | `python eval.py setting/MVSFormerPP_init.json` |
| 完整流程 | `python eval.py setting/MVSFormerPP_PMR.json` |
| 只训练 | `python train.py setting/MVSFormerPP_PMR.json` |

### 批量评测

在仓库根目录用一条命令跑整个数据集：

```bash
bash scripts/run_all_scenes.sh setting/MVSFormerPP_PMR.json output/MVSFormerPP_eval/DTU_PMR
```

默认数据目录是 `data/PME/MVSFormerPP/DTU`；其他数据集作为第三个参数传入。常用选项：`--resume` 跳过已完成场景，`--only <scene>` / `--start <scene>` 选择场景，`--summary-only` 只汇总已有结果。每个场景的结果写到 `<output_base>/<scene>/<timestamp>/`，汇总文件写到 `<output_base>/`。

### Visdom

Visdom 是可选的。训练会自动连接 Visdom 服务，不需要命令行开关。训练前启动服务：

```bash
python -m visdom.server
```

然后打开 `http://localhost:8097`。服务运行时，`progress` 面板、`loss1` 曲线以及 `combinedMax` / `combinedMin` 对比图会实时更新。未安装 Visdom 或服务未启动时，训练继续运行，只是不显示日志。

### 评测已有结果

把配置中的 `"checkpoint"` 设为相对于该配置 `output_path` 的检查点路径，然后运行 `eval.py`：

```json
"checkpoint": "20260101_120000/checkpoint_60.pth"
```

只有当检查点的训练 epoch 达到配置里的目标 `epoch` 时，`eval.py` 才会跳过训练并直接评测；否则会从该检查点继续训练到目标 epoch。`"checkpoint"` 为空时会新建运行并从零训练。

## 配置说明

所有实验都由 `setting/` 下的 JSON 配置驱动。`MVSFormerPP_PMR.json` 是 PME 的主配置；其余配置只改变一个因素（渲染器、消融、采样、外观或数据集），文件名即可说明。

每个配置只对应一个场景。要运行其他场景，复制配置并修改 `data_path` 与 `output_path`：

```bash
cp setting/MVSFormerPP_PMR.json setting/MVSFormerPP_PMR_scan37.json
# 修改 data_path -> data/PME/MVSFormerPP/DTU/scan37
# 修改 output_path -> output/MVSFormerPP_eval/DTU_PMR/scan37
python eval.py setting/MVSFormerPP_PMR_scan37.json
```

## 许可证

本仓库的源代码以 [MIT 许可证](LICENSE) 发布。

数据集单独以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布，但有以下例外与署名要求：

- DTU 派生内容仍受 DTU 数据集条款（citeware）约束。
- 稠密点云是 [MVSFormer++](https://github.com/maybeLx/MVSFormerPlusPlus)（Apache-2.0）的派生输出；本仓库不包含 MVSFormer++ 的源代码。
- 本代码使用的第三方包（PyTorch3D、nvdiffrast、gsplat、Open3D 等）各自遵循其原有许可证。

使用数据时，请同时引用数据 DOI 以及 DTU、BlendedMVS 的原始论文。

## 引用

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

## 致谢

本工作使用 [MVSFormer++](https://github.com/maybeLx/MVSFormerPlusPlus)（Cao 等，ICLR 2024）生成稠密点云，使用 [DTU 数据集](https://roboimagedata.compute.dtu.dk/)（Aanæs 等，IJCV 2016）与 [BlendedMVS](https://github.com/YoYo000/BlendedMVS)（Yao 等，CVPR 2020），并采用 [2DGS 发布版](https://github.com/hbb1/2d-gaussian-splatting)（Huang 等，SIGGRAPH 2024）的 DTU 预处理图像。基线渲染器使用 [nvdiffrast](https://github.com/NVlabs/nvdiffrast) 与 [PyTorch3D](https://github.com/facebookresearch/pytorch3d)，球谐函数由 [gsplat](https://github.com/nerfstudio-project/gsplat) 计算。

## 免责声明

本仓库为研究代码，按“原样”提供，不附带任何形式的担保，不适用于安全关键或生产环境。

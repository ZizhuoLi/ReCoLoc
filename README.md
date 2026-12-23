# Matched, but Where? Query-Conditioned Point Prediction for 3DGS-based Visual Localization

![ReCoLoc](https://img.shields.io/badge/ReCoLoc-Official%20Implementation-blue)
![ICLR 2027](https://img.shields.io/badge/ICLR-2027-orange)
[![arXiv](https://img.shields.io/badge/arXiv-2612.37525-b31b1b)](https://arxiv.org/abs/2612.37525)
[![Project Page](https://img.shields.io/badge/Project-Page-087F73)](https://zizhuoli.github.io/ReCoLoc/)

Zizhuo Li†, Yifan Lu†, Jiajun Le, Xingyu Jiang, Linfeng Tang\*, Hao Zhang, Jiayi Ma\*

† Equal contribution. \* Corresponding authors.

This is the official **ReCoLoc** implementation of our ICLR 2027 paper [Matched, but Where? Query-Conditioned Point Prediction for 3DGS-based Visual Localization](https://arxiv.org/abs/2612.37525). Visit the [project page](https://zizhuoli.github.io/ReCoLoc/) for the interactive 3D demo, localization videos, and benchmark results.

Direct 2D-3D matching against a 3D Gaussian Splatting (3DGS) scene usually returns the center of the matched Gaussian. A Gaussian covers a region, so even a correct match gives an inaccurate 3D point. ReCoLoc treats each Gaussian as a retrievable region and equips it with a coordinate function that predicts the 3D point from the query descriptor.

<div align="center">
  <img src="./assets/motivation.png" width="95%">
  <br/>
</div>

## 🧠 Method Overview
- **Contribution-weighted identity encoding:** The multiview descriptors of a Gaussian are averaged with its rendering contributions as weights, which gives the identity descriptor used for retrieval.
- **Query-conditioned coordinate decoding:** An affine function, fitted in closed form for every Gaussian, maps a query descriptor to a 3D position inside the retrieved region.
- **Correspondence-aware landmark selection:** Candidates are scored on held-out mapping views by retrieval and reprojection accuracy together, and the best ones are kept in every spatial neighborhood.
- **Shared-subspace map compression:** Tiny-ReCoLoc projects descriptors and coordinate functions onto one 64-dimensional basis and reduces the map from 50.03 to 7.45 MiB.

<div align="center">
  <img src="./assets/overview.png" width="95%">
  <br/>
</div>

## 📊 Results
Errors are scene-averaged medians [cm/°]. Recall [%] is given at 5 cm, 5° / 2 cm, 2° / 1 cm, 1° on 7-Scenes and 12-Scenes, and at 50 cm, 5° / 15 cm, 5° on Cambridge Landmarks. PR denotes pose refinement. The best recall is bold.

| Method | 7-Scenes<br>error | 7-Scenes<br>recall | 12-Scenes<br>error | 12-Scenes<br>recall | Cambridge<br>error | Cambridge<br>recall |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| DSAC* | 1.07/0.35 | 97.8 / 80.7 / - | 0.5/0.25 | 99.8 / 96.7 / - | 18.5/0.33 | - |
| ACE | 1.10/0.34 | 97.1 / 83.3 / 56.3 | 0.7/0.26 | **100.0** / 97.2 / 75.0 | 17.4/0.31 | 78.7 / 43.1 |
| GSplatLoc | 1.40/0.37 | 78.0 / - / 34.6 | 1.4/0.26 | 91.9 / 70.3 / 45.4 | 16/0.48 | - |
| ACE+GS-CPR | 0.8/0.25 | **99.9** / 92.9 / 66.0 | 0.5/0.21 | **100.0** / 98.7 / 87.1 | 15/0.33 | 84.6 / 56.8 |
| STDLoc | 1.32/0.33 | 96.9 / 79.5 / 40.1 | 0.56/0.25 | 98.7 / 96.2 / 82.4 | 11.2/0.19 | 92.4 / 65.5 |
| STDLoc (PR) | 0.68/0.22 | 99.2 / 93.5 / 73.0 | 0.33/0.14 | 98.3 / 97.8 / 93.2 | 8.7/0.13 | 94.1 / 72.3 |
| ULF-Loc | 1.11/0.31 | 98.0 / 84.4 / 50.0 | 0.50/0.21 | 98.8 / 97.5 / 87.6 | 12.9/0.22 | 88.2 / 58.6 |
| ULF-Loc (PR) | 0.71/0.20 | 98.5 / 91.1 / 73.3 | 0.36/0.16 | 97.3 / 96.7 / 92.2 | 8.7/0.14 | 92.8 / 69.1 |
| SplitGS-Loc | 1.0/0.26 | 98.9 / 88.3 / 52.4 | 0.46/0.20 | 99.4 / 98.4 / 89.8 | 8.7/0.15 | 94.2 / 73.4 |
| SplitGS-Loc (PR) | 0.6/0.19 | 99.4 / 91.4 / 67.1 | 0.42/0.18 | 99.7 / 99.2 / 92.3 | - | - |
| **Tiny-ReCoLoc** | 0.79/0.22 | 99.1 / 92.1 / 68.3 | 0.33/0.14 | 99.7 / 99.2 / 94.8 | 6.2/0.11 | 95.9 / 81.0 |
| **ReCoLoc** | 0.78/0.22 | 99.1 / 92.2 / 68.3 | 0.33/0.14 | 99.7 / 99.2 / 94.9 | 6.3/0.11 | **96.0** / **81.8** |
| **ReCoLoc (PR)** | 0.55/0.18 | 99.4 / **95.2** / **80.3** | 0.31/0.14 | 99.9 / **99.5** / **96.7** | - | - |

ReCoLoc stores 50.03 MiB per scene and Tiny-ReCoLoc 7.45 MiB.

## 🏗️ Installation
We tested the code with Python 3.10, PyTorch 2.4.1 and CUDA 12.4 on an NVIDIA RTX 4090.
```shell
git clone https://github.com/ZizhuoLi/ReCoLoc.git && cd ReCoLoc
git submodule update --init third_party/EDM
conda create -n recoloc python=3.10 -y && conda activate recoloc
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
bash scripts/download_weights.sh        # SuperPoint and EDM
```
gsplat compiles its CUDA kernels on first use, which takes a few minutes and needs a CUDA 12 toolkit (`nvcc` on the `PATH` and `CUDA_HOME` set).

## 🗂️ Data
Both indoor datasets use the SfM pseudo ground truth of [Brachmann et al.](https://github.com/tsattler/visloc_pseudo_gt_limitations)
```shell
pip install gdown
bash scripts/download_7scenes.sh
bash scripts/download_12scenes.sh
```
Cambridge Landmarks also needs masks of dynamic objects and sky from [Mask2Former](https://github.com/facebookresearch/Mask2Former):
```shell
git submodule update --init third_party/Mask2Former
pip install opencv-python-headless==4.10.0.84 timm==1.0.32
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git@8b61e102e7708427e039ecd9691bf159f4d34e5d'
(cd third_party/Mask2Former/mask2former/modeling/pixel_decoder/ops && python setup.py build install)
bash scripts/download_cambridge.sh
```

<details>
<summary>Expected layout</summary>

```
datasets
├── 7scenes
│   ├── 7scenes_reference_models/{scene}/sfm_gt/{cameras.bin,images.bin,points3D.bin,list_test.txt}
│   └── {scene}/seq-XX/frame-XXXXXX.color.png
├── 12scenes
│   ├── 12scenes_reference_models/{scene}/sfm_gt/...
│   └── {scene}/data/frame-XXXXXX.color.jpg
└── cambridge/{scene}
    ├── dataset_test.txt
    ├── sparse/0/{cameras.bin,images.bin,points3D.bin}
    └── processed/{masks.pkl,seqX/frameXXXXX.png}
```

Paths are set in `configs/*.yaml`.
</details>

The archives take about 25 GB for 7-Scenes, 17 GB for 12-Scenes and 27 GB for Cambridge Landmarks. Building a map needs up to 15 GB of temporary disk space in `outputs`.

## 🚀 Usage
Run the full pipeline on a dataset, or only on some of its scenes:
```shell
bash scripts/run.sh 7scenes
bash scripts/run.sh cambridge ShopFacade
```
The individual steps are:
```shell
python reconstruct.py --config configs/7scenes.yaml --scenes heads   # train an RGB 3DGS
python build_map.py   --config configs/7scenes.yaml --scenes heads   # build the full and tiny maps
python localize.py    --config configs/7scenes.yaml --scenes heads   # direct matching, add --tiny for Tiny-ReCoLoc
python refine.py      --config configs/7scenes.yaml --scenes heads   # pose refinement, indoor datasets only
python summarize.py   --config configs/7scenes.yaml                  # result tables
```
Results are written to `outputs/{dataset}/{scene}`. `build_map.py` also accepts any 3DGS scene in the standard PLY format, saved as `gaussians.ply` in that folder. `reconstruct.py` skips scenes where this file exists.

## 🧩 Code Structure

| File | Content |
|:--|:--|
| `recoloc/observations.py` | Rendering contributions and local coordinate targets (Sec. 3.2) |
| `recoloc/mapping.py` | Identity encoding, coordinate decoding and landmark selection (Sec. 3.2 and 3.3) |
| `recoloc/compression.py` | Shared-subspace map compression (Sec. 3.4) |
| `recoloc/localizer.py`, `recoloc/refinement.py` | Direct matching and pose refinement (Sec. 3.5) |
| `recoloc/reconstruction.py` | RGB 3DGS training (App. A.1) |

## 📝 Citation
If you find this code useful for your research, please use the following BibTeX entry.
```bibtex
@inproceedings{li2027recoloc,
  title={Matched, but Where? Query-Conditioned Point Prediction for 3DGS-based Visual Localization},
  author={Li, Zizhuo and Lu, Yifan and Le, Jiajun and Jiang, Xingyu and Tang, Linfeng and Zhang, Hao and Ma, Jiayi},
  booktitle={ICLR},
  year={2027},
  url={https://arxiv.org/abs/2612.37525}
}
```

## 📄 License
The code is released for non-commercial research and evaluation under the [Gaussian-Splatting License](LICENSE.md), because the 3DGS training derives from the original implementation. See [THIRD_PARTY.md](THIRD_PARTY.md) for the other components.

## 🙋‍♂️ Acknowledgements
We build upon [3DGS](https://github.com/graphdeco-inria/gaussian-splatting), [gsplat](https://github.com/nerfstudio-project/gsplat), [STDLoc](https://github.com/zju3dv/STDLoc), [ULF-Loc](https://github.com/Cyril-gyd/ULF-Loc), [SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork), [EDM](https://github.com/chicleee/EDM) and [PoseLib](https://github.com/PoseLib/PoseLib). We thank the authors for sharing their work.

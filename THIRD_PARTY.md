# Third-party notices

ReCoLoc builds on the following projects. Their licenses apply to the parts listed here.

- **3D Gaussian Splatting** (Inria, MPII), Gaussian-Splatting License, see [LICENSE.md](LICENSE.md): optimization and density control in `recoloc/reconstruction.py`.
- **STDLoc** (ZJU3DV), MIT License, reproduced below: spatially distributed landmark sampling, the use of masks, and the Cambridge preprocessing. The faiss variant of the sampling follows **ULF-Loc**.
- **SuperPoint in PyTorch** (Paul-Edouard Sarlin and Rémi Pautrat), MIT License, reproduced below: non-maximum suppression, score decoding and descriptor sampling in `recoloc/superpoint.py`.
- **SuperPoint** (Magic Leap): the weights are downloaded from the official repository and may only be used for non-commercial research.
- **PyTorch3D** (Meta Platforms), BSD 3-Clause License: the quaternion conversion in `recoloc/gaussians.py`.
- **EDM** (Apache-2.0) and **Mask2Former** (MIT) are included as submodules.

## MIT License

```
Copyright (c) 2025 ZJU3DV (STDLoc)
Copyright (c) 2018 Paul-Edouard Sarlin & Rémi Pautrat (SuperPoint in PyTorch)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```

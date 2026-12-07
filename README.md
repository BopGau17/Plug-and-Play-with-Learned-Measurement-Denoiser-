# Plug-and-Play-with-Learned-Measurement-Denoiser

## Overview

This repository contains the implementation for the paper measurement denoising in plug-and-play. In this paper, we trained a measurement denoiser that acts as replacement of the proximal step incorporated in the Alternating Direction Method of Multipliers (ADMM). Specifically, this paper utilize the well-established gradient-step denoiser [1] in a conditional manner to incorporate the measurement into the denoiser. The denoiser can be used in the Plug-and-Play fashion using the characterization of proximal mapping for general non-convex function [2].  

## Dependencies

This implementation relies on the [deepinv](https://deepinv.org) library [3] and [torch](https://docs.pytorch.org/docs/2.15/torch.html) library for image configuration and plotting purposes. 

## Directory structure

| File/Folder   | Purpose / Content |
| :---          | :---:             | 
| Left-aligned  |  Left-aligned     | 
| configs       | Contains the configuration files for both training and evaluation required runs.  |
| scripts       | Contains the run scripts for evaluation, including the result tables and images from the paper.     |
| src           | Contains the main implemented functions, definition of main methods and utility functions.    |
| figures       | The results in the paper.    |
| README.md     | This documentation, which describe this directory.     |

## Evaluate Tables 2 and 3

Use Python 3.10–3.13. The commands below use Python 3.12 and run from the repository root in a fresh environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Linux or Windows, install the matched PyTorch wheels before installing the project. The evaluation YAMLs select CUDA by default. For example, on a machine with a driver that supports CUDA 12.6, use:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
```

For a CPU install on Linux or Windows, use the index URL `https://download.pytorch.org/whl/cpu` and set `execution.device: cpu` in the YAML. On macOS, install from PyPI using the same versions and set the YAML device to `cpu`. See [PyTorch's wheel instructions](https://pytorch.org/get-started/previous-versions/#v280) for platform and CUDA options.

```bash
python -m pip install -e .
python -m pip check
python -c "from scripts import comparison_act"
python -m scripts.run_comparison --config configs/experiments/evaluation/table2_deblurring.yaml --dry-run
python -m scripts.run_comparison --config configs/experiments/evaluation/table3_cdp.yaml --dry-run
```

A dry run expands the YAML and builds the run arguments. It plans 33 Table 2 runs and 9 Table 3 runs with the supplied configs. Full execution also requires:

- **Datasets and downloaded weights.** The pipeline uses DIV2K as training and validation, and the BSDS500 test split. DeepInverse downloads missing data under `paths.base_dir`. Table 2 also downloads (pretrained) GSDRUNet and AlexNet weights for the LPIPS metric.
- **Local checkpoints and Folder logics.**  With `checkpoint_source: user`, point `paths.ckpt_root` at your checkpoint root. With `checkpoint_source: pretrained`, point `pretrained_root` under the model section at the author-provided root. The default Phase 2 MADMM checkpoint is under `phase2/DIV2K/<operation>/ckpts/ckp_best.pth.tar`. Denoising-as-preprocessing variants require `pure_denoising/<operation>/ckpts/ckp_best.pth.tar`.

Remove `--dry-run` to execute. The runner writes per-run JSON and `summary.json` beneath `paths.out_dir/<experiment name>`. Relative paths are resolved from the directory in which Python is launch.

## Credits amd Acknowledgements

This directory was created by Thai Duong Nguyen. It was developed at the Institute of Mathematics, TU Berlin, and Campus Institute of Data Science (CIDAS), George-August University of Göttingen.

The author TDN acknowledges funding by Deutsche Forschungsgemeinschaft
(DFG, German Research Foundation), project 572825596. The authors gratefully acknowledge the computing time granted by the
Resource Allocation Board and provided on the supercomputer Emmy/Grete
at NHR-Nord@Göttingen as part of the NHR infrastructure. The
calculations for this research were conducted with computing resources
under the project nhr\_ni\_starter\_29201. [Gabriele Steidl](https://www.tu.berlin/imageanalysis/ueber-uns/team/prof-dr-gabriele-steidl) acknowledges funding as CNRS Fellows Ambassador (2026-2028).

## References

[1] Hurault, S., Leclaire, A., &amp; Papadakis, N. (2022). Proximal Denoiser for Convergent Plug-and-Play Optimization with Nonconvex Regularization. arXiv e-prints (arXiv:2201.13256). https://doi.org/10.48550/arXiv.2201.13256. 

[2] Gribonval, R., &amp; Nikolova, M. (2020). A Characterization of Proximity Operators. Journal of Mathematical Imaging and Vision, 62(6-7), 773–789, Springer. https://doi.org/10.1007/s10851-020-00951-y.

[3] Tachella, J., Terris, M., Hurault, S., Wang, A., Chen, D., Nguyen, M.-H., et al. (2025). DeepInverse: A Python package for solving imaging inverse problems with deep learning. arXiv e-prints (arXiv:2505.20160). https://doi.org/10.48550/arXiv.2505.20160.
# Plug-and-Play-with-Learned-Measurement-Denoiser

## Overview

This repository contains the code for our work on learned measurement denoising in plug-and-play reconstruction. We train a measurement-conditioned denoiser to replace the data-fidelity proximal step in ADMM. The denoiser builds on the gradient-step denoiser [1] and takes the observed measurement as an additional input. The characterization of proximity operators for nonconvex functions [2] provides the basis for using the denoiser in ADMM.

Authors: Thai Duong Nguyen, Oleh Melnyk, Gabriele Steidl.

## Installation

The code uses [PyTorch](https://pytorch.org/) and [DeepInverse](https://deepinv.org/) [3]. Use Python 3.10–3.13. The examples below use Python 3.12. Run them from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

The evaluation configs select CUDA by default. On Linux or Windows with CUDA 12.6 support, install the matching PyTorch and TorchVision builds:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
```

For CPU on Linux or Windows, use `https://download.pytorch.org/whl/cpu` as the index URL. On macOS, install the same package versions from PyPI. For either CPU setup, set `execution.device: cpu` in the YAML you plan to run. See the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v280) for other wheel options.

```bash
python -m pip install -e .
python -m pip check
```

## Directory structure

| Path | Contents |
| --- | --- |
| `configs/` | YAML files for training and evaluation. |
| `scripts/` | Entry points for reproducing the tables and figures. |
| `src/` | Reconstruction algorithms, models, data pipeline, and training code. |
| `figures/` | Figures from the paper. |

## Data and checkpoints

The table evaluations use DIV2K for training and validation and CBSD68 images from BSDS500 for testing. DeepInverse downloads missing data under `paths.base_dir`. Table 2 and Figure 1 also download GSDRUNet weights and the AlexNet weights used by LPIPS.

For your own checkpoints, set `checkpoint_source: user` and point `paths.ckpt_root` at your training output directory, usually `./training_runs`. For the released weights, set `checkpoint_source: pretrained` and `pretrained_root: ./pretrained_models` in the model section. The Table 3 YAML calls this section `models`. Relative paths are resolved from the directory where you run Python.

| Checkpoint | Path relative to the selected checkpoint root |
| --- | --- |
| Phase 2 measurement denoiser | `phase2/DIV2K/<operation>/ckpts/ckp_best.pth.tar` |
| Preprocessing denoiser | `pure_denoising/<operation>/ckpts/ckp_best.pth.tar` |
| Phase 3 scale-1 denoiser | `phase3/Deblurring/mu_1e-3/ckpt_best.pth.tar` |

Use `Deblurring`, `CT`, or `CodedDiffraction` for `<operation>`. The Phase 2 and preprocessing files should contain a `state_dict` entry. The evaluator also finds these files one subdirectory below `ckpts/`. Figure 2 uses only the Phase 2 checkpoint.

For a standalone Phase 3 deblurring checkpoint, set `use_model: p3`, `mu_p3: 1e-3`, and `scaled_p3: false` in the model section of the Table 2 or Figure 1 YAML. Use `mu_p3: 1e-4` and the corresponding `mu_1e-4/` directory for the other released setting. The standalone file can contain a plain `state_dict` or wrap the weights under `state_dict` or `best_model_p3`.

## Evaluate Tables 2 and 3

```bash
python -m scripts.run_comparison --config configs/experiments/evaluation/table2_deblurring.yaml --dry-run
python -m scripts.run_comparison --config configs/experiments/evaluation/table3_cdp.yaml --dry-run
```

With the supplied configs, the dry runs list 33 comparisons for Table 2 and 9 for Table 3. Remove `--dry-run` to run the comparisons. The runner writes individual JSON files and `summary.json` under `paths.out_dir/<experiment name>/`.

For the full Table 3 run, fill in `AF.num_init_AF`, `AF.tol_AF`, and `AF.noise_lvl_range` if they are missing from your YAML. The denoised AF variant uses the noise level range.

## Reproduce Figures 1–3

```bash
python -m scripts.run_image1
python -m scripts.run_image2
python -m scripts.run_image3
```

The runners use the corresponding `image*.yaml` files in `configs/experiments/evaluation/` and save a PNG under `paths.out_dir/<experiment name>/`. Figure 1 reports AlexNet LPIPS. Figure 2 reports PSNR. Figure 3 shows amplitude and phase PSNR and prints complex SNR.

## Credits and acknowledgements

Thai Duong Nguyen wrote the code at the Institute of Mathematics, TU Berlin, and the Campus Institute of Data Science (CIDAS), George-August University of Göttingen.

Thai Duong Nguyen acknowledges funding from the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation), project 572825596. The authors thank the Resource Allocation Board for granting computing time on the Emmy/Grete supercomputer at NHR-Nord@Göttingen as part of the NHR infrastructure. The calculations used resources under project `nhr_ni_starter_29201`.

[Gabriele Steidl](https://www.tu.berlin/imageanalysis/ueber-uns/team/prof-dr-gabriele-steidl) acknowledges funding as a CNRS Fellows Ambassador (2026–2028).

## References

[1] Hurault, S., Leclaire, A., and Papadakis, N. (2022). Proximal Denoiser for Convergent Plug-and-Play Optimization with Nonconvex Regularization. arXiv:2201.13256. [DOI](https://doi.org/10.48550/arXiv.2201.13256)

[2] Gribonval, R., and Nikolova, M. (2020). A Characterization of Proximity Operators. *Journal of Mathematical Imaging and Vision*, 62(6–7), 773–789. [DOI](https://doi.org/10.1007/s10851-020-00951-y)

[3] Tachella, J., Terris, M., Hurault, S., Wang, A., Chen, D., Nguyen, M.-H., et al. (2025). DeepInverse: A Python package for solving imaging inverse problems with deep learning. arXiv:2505.20160. [DOI](https://doi.org/10.48550/arXiv.2505.20160)

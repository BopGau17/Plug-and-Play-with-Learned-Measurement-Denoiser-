# Plug-and-Play-with-Learned-Measurement-Denoiser

This repository contains the implementation for the paper measurement denoising in plug-and-play. In this paper, we trained a measurement denoiser that acts as replacement of the proximal step incorporated in the Alternating Direction Method of Multipliers (ADMM). 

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

- **Datasets and downloaded weights.** The pipeline uses DIV2K and the BSDS500 test split. DeepInverse downloads missing data under `paths.base_dir`. Table 2 also downloads GSDRUNet and AlexNet weights for its pretrained priors and LPIPS metric.
- **Local checkpoints.** The ZIP does not include trained checkpoints. With `checkpoint_source: user`, point `paths.ckpt_root` at your checkpoint root. With `checkpoint_source: pretrained`, point `pretrained_root` under the model section at the author-provided root. The default Phase 2 MADMM checkpoint is under `phase2/DIV2K/<operation>/ckpts/ckp_best.pth.tar`. Denoised-initialization variants require `pure_denoising/<operation>/ckpts/ckp_best.pth.tar`. Both files can also sit one directory below `ckpts` and must contain a `state_dict`. The operation directories are `Deblurring` and `CodedDiffraction`.
- **Table 3 AF settings.** Fill in `AF.num_init_AF` and `AF.tol_AF` with the original experiment values. The denoised AF variant also needs `AF.noise_lvl_range` with `[start, stop, step]`. To run just the three MADMM comparisons while AF settings are unavailable, set `experiments.method: [MADMM]` in the shipped Table 3 YAML.

Remove `--dry-run` to execute. The runner writes per-run JSON and `summary.json` beneath `paths.out_dir/<experiment name>`. Relative paths are resolved from the directory in which you launch Python.

Table 3 generates a fresh set of measurements in a cache keyed by the configured seed, mask type, mask count, gain, image size, and split sizes. The variants share those masks and observations, including when you reopen the cache on another device.

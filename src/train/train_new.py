"""Central entry point for the three-stage learned-denoiser training pipeline.

Examples
--------
python -m src.train.train --config configs/experiments/train/phase1/phase1_deblurring.yaml
python -m src.train.train --config configs/experiments/train/phase2/phase2_div2k_cdp.yaml
python -m src.train.train --config path/to/combined_training.yaml --phase all
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import torch
from omegaconf import DictConfig, OmegaConf

from src.train.training_phases.phase1 import run_phase1
from src.train.training_phases.phase2 import run_phase2
from src.train.training_phases.phase3 import run_phase3
from src.utils.gen_utils import set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_PHASES = ("phase1", "phase2", "phase3", "all")


# These are the configuration entries accessed by each phase runner. Checking
# them before starting prevents a multi-phase run from failing halfway through.
PHASE_REQUIRED_KEYS = {
    "phase1": (
        "training.epoch_p1",
        "training.lr_p1",
        "training.weight_decay_p1",
        "training.epoch_step_p1",
        "training.gamma_p1",
        "training.min_noise",
        "training.max_noise",
        "training.batch_size",
        "training.num_workers",
    ),
    "phase2": (
        "training.epoch_p2",
        "training.lr_p2",
        "training.weight_decay_p2",
        "training.epoch_step_p2",
        "training.gamma_p2",
        "training.min_noise",
        "training.max_noise",
        "training.noise_step",
        "training.batch_size",
        "training.num_workers",
        "training.warmup_phase1",
        "training.warmup_phase2",
        "training.use_bias",
    ),
    "phase3": (
        "training.epoch_p3",
        "training.lr_p3",
        "training.weight_decay_p3",
        "training.epoch_step_p3",
        "training.gamma_p3",
        "training.min_noise",
        "training.max_noise",
        "training.noise_step",
        "training.warmup_phase2",
        "training.num_subit_p3",
        "training.mu_p3",
        "training.eps_tol_p3",
        "training.tol_p3",
        "training.alpha_p3",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the learned measurement denoiser."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the experiment YAML configuration.",
    )
    parser.add_argument(
        "--phase",
        choices=SUPPORTED_PHASES,
        default=None,
        help=(
            "Optionally override training.phase in the YAML. 'all' runs the "
            "applicable phases in sequence and requires settings for each."
        ),
    )
    return parser.parse_args()


def _require_config_keys(cfg: DictConfig, phases: Iterable[str]) -> None:
    missing = []
    for phase in phases:
        for key in PHASE_REQUIRED_KEYS[phase]:
            if OmegaConf.select(cfg, key) is None:
                missing.append(key)
    if missing:
        missing = sorted(set(missing))
        raise ValueError(
            "The selected training phase(s) require configuration entries "
            "that are missing from the YAML: " + ", ".join(missing)
        )


def _prepare_config(config_path: Path, phase_override: str | None) -> DictConfig:
    if not config_path.is_file():
        raise FileNotFoundError(f"Training configuration not found: {config_path}")

    cfg = OmegaConf.load(config_path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"Expected a YAML mapping in {config_path}")

    # Permit the defaults below to be added even when the YAML uses struct mode.
    OmegaConf.set_struct(cfg, False)

    if OmegaConf.select(cfg, "experiments.operation") is None:
        raise ValueError("The YAML must define experiments.operation.")
    if OmegaConf.select(cfg, "experiments.seed") is None:
        raise ValueError("The YAML must define experiments.seed.")

    if OmegaConf.select(cfg, "paths") is None:
        cfg.paths = {}
    if OmegaConf.select(cfg, "execution") is None:
        cfg.execution = {}
    if OmegaConf.select(cfg, "training") is None:
        cfg.training = {}

    cfg.paths.project_root = str(PROJECT_ROOT)
    if OmegaConf.select(cfg, "paths.base_dir") is None:
        cfg.paths.base_dir = str(PROJECT_ROOT / "data")
    if OmegaConf.select(cfg, "paths.out_dir") is None:
        cfg.paths.out_dir = str(PROJECT_ROOT / "training_runs")

    if OmegaConf.select(cfg, "execution.device") is None:
        cfg.execution.device = "cuda" if torch.cuda.is_available() else "cpu"

    if phase_override is not None:
        cfg.training.phase = phase_override
    if OmegaConf.select(cfg, "training.phase") is None:
        raise ValueError(
            "Set training.phase in the YAML or select it with --phase."
        )

    phase = str(cfg.training.phase).lower()
    if phase not in SUPPORTED_PHASES:
        raise ValueError(
            f"Unsupported training phase {cfg.training.phase!r}. "
            f"Choose one of: {', '.join(SUPPORTED_PHASES)}."
        )
    cfg.training.phase = phase

    # Normalize paths once. Phase runners can safely use pathlib operations.
    for key in ("base_dir", "out_dir"):
        value = Path(getattr(cfg.paths, key)).expanduser()
        if not value.is_absolute():
            value = PROJECT_ROOT / value
        setattr(cfg.paths, key, value)

    device = str(cfg.execution.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"The configuration requests {device}, but CUDA is unavailable. "
            "Set execution.device: cpu to run locally without a GPU."
        )
    cfg.execution.device = device

    return cfg


def _phases_to_run(cfg: DictConfig) -> list[str]:
    selected = cfg.training.phase
    operation = str(cfg.experiments.operation).replace(" ", "").lower()
    is_coded_diffraction = operation in {"codeddiffraction", "coded_diffraction"}

    if selected == "all":
        # CodedDiffraction is intentionally trained from phase 2; it has no
        # phase-1 ShotNoise warm-up stage in this project.
        phases = ["phase2", "phase3"] if is_coded_diffraction else [
            "phase1", "phase2", "phase3"
        ]
    else:
        phases = [selected]

    if is_coded_diffraction and "phase1" in phases:
        raise ValueError(
            "Phase 1 is not used for CodedDiffraction (ShotNoise). "
            "Start with the phase-2 CodedDiffraction configuration instead."
        )

    return phases


def main() -> None:
    args = parse_args()
    cfg = _prepare_config(args.config, args.phase)
    phases = _phases_to_run(cfg)
    _require_config_keys(cfg, phases)

    set_seed(int(cfg.experiments.seed))

    runners = {
        "phase1": run_phase1,
        "phase2": run_phase2,
        "phase3": run_phase3,
    }
    for phase in phases:
        print(f"\nStarting {phase} for {cfg.experiments.operation}...")
        runners[phase](cfg)
        print(f"Finished {phase}.")


if __name__ == "__main__":
    main()

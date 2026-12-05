import torch

from omegaconf import OmegaConf
import argparse
from pathlib import Path

# for running the training phases
from src.train.training_phases.phase1 import run_phase1
from src.train.training_phases.phase2 import run_phase2
from src.train.training_phases.phase3 import run_phase3 
from src.utils.gen_utils import set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_PHASES = ("phase1", "phase2", "phase3", "all")

# ---- Protect before failing with quick check of required TRAINING parameters :) ----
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



def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the conditional measurement denoiser."
    )

    parser.add_argument("--config", type=Path,
                        required=True, help="Path to the experiment the YAML configuration file")
    
    # define the global arguments:
    parser.add_argument(
        "--phase",
        choices=SUPPPORTED_PHASES,
        default=None,
        help="Override the phase specified in the YAML configuration.",
    )

    return parser.parse_args()

def main():
    args = parse_args()

    if args.config is None:
        raise ValueError("Pass a training YAML with --config.")

    cfg = OmegaConf.load(args.config)

    if OmegaConf.select(cfg, "paths") is None:
        cfg.paths = {}
    if OmegaConf.select(cfg, "execution") is None:
        cfg.execution = {}

    # Safeguard against missing config
    OmegaConf.set_struct(cfg, False)
    cfg.paths.project_root = str(PROJECT_ROOT)
    if OmegaConf.select(cfg, "paths.base_dir") is None:
        cfg.paths.base_dir = str(PROJECT_ROOT / "data")
    if OmegaConf.select(cfg, "paths.out_dir") is None:
        cfg.paths.out_dir = str(PROJECT_ROOT / "training_runs")
    if OmegaConf.select(cfg, "execution.device") is None:
        cfg.execution.device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.phase is not None:
        cfg.training.phase = args.phase
    if OmegaConf.select(cfg, "training.phase") is None:
        raise ValueError("Set training.phase in the YAML or pass --phase.")

    set_seed(cfg.experiments.seed)
    phase= cfg.training.phase

    if phase in ["phase1", "all"]:
        run_phase1(cfg)
    if phase in ["phase2", "all"]:
        run_phase2(cfg)
    if phase in ["phase3", "all"]:
        run_phase3(cfg)

if __name__ == "__main__":
    main()

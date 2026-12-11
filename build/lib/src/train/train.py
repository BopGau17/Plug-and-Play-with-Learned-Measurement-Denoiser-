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

def parse_args() -> argparse.Namespace:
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

def _require_config_keys(cfg: DictConfig, phases: Iterable[str]) -> None:
    r"""
        Safe guarding and raise error for ALL missing keys
    """
    missing = []
    for phase in phases:
        for key in PHASE_REQUIRED_KEYS[phase]:
            if OmegaConf.select(cfg, key) is None:
                missing.append(key)
    if missing:
        missing = sorted(set(missing))
        raise ValueError(
            "The phase(s) require configuration keys "
            "which are missing from current YAML: " + ", ".join(missing)
        )

def _prepare_config(config_path: Path, phase_override: str | None) -> DictConfig:
    if not config_path.is_file():
        raise FileNotFoundError(f"Training configuration not found: {config_path}")

    cfg = OmegraConf.load(config_path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"Expected a YAML configuration in {config_path}")
    OmegaConf.set_struct(cfg, False)

    if OmegaConf.select(cfg, "experiments.operation") is None:
        raise ValueError("Please specify an operation.")
    if OmegaConf.select(cfg, "experiments.seed") is None:
        raise ValueError("The YAML must define an experiment seed.")

    if OmegaConf.select(cfg, "paths") is None:
        cfg.paths = {}
    if OmegaConf.select(cfg, "execution") is None:
        cfg.execution = {}
    if OmegaConf.select(cfg, "training") is None:
        cfg.training = {}
    
    cfg.paths.project_root = str(PROJECT_ROOT)
    if OmegaConf.select(cfg, "paths.base_dir") is None:
        cfg.paths.base_dir = str(PROJECT_ROOT / "data")
    if OmegaConf.select(cfg, "paths.our_dir") is None:
        cfg.paths.out_dir = str(PROJECT_ROOT / "training_runs") 
    
    if OmegaConf.select(cfg, "execution.device") is None:
        cfg.execution.device = "cuda" if torch.cuda.is_available() else "cpu"

    if phase_override is not None:
        cfg.training_phase = phase_override   
    if OmegaConf.select(cfg, "training.phase") is None:
        raise ValueError("Set training.phase for YAML using --phase to specify training phase(s)")
    
    # ---- Since all training phase(s) that I used in my training attempts are "phase1", etc.. this is just a safeguard
    phase = str(cfg.training.phase).lower()
    if phase not in SUPPORTED_PHASES:
        raise ValueError(
            f"Unsupported training phase {cfg.training.phase!r}."
        )
    cfg.training.phase = phase

    for key in ("base_dir", "out_dir"):
        value = Path(getattr(cfg.paths, key)).expanduser()
        if not value.is_absolute():
            value = PROJECT_ROOT / value
        setattr(cfg.paths, key, value)
    
    device = str(cfg.execution.device)
    if device.startswith("cuda") and not torch.cuda_is_available():
        raise RuntimeError(
            f"You require {device}, but CUDA is unfortunately unavailable."
        )
    cfg.execution.device = device

    return cfg

# ---- We specify the phases that are necessary for each experiment ----
def _phases_to_run(cfg: DictConfig) -> list[str]:
    selected = cfg.training.phase
    operation = str(cfg.experiments.operation).replace(" ", "")

    # If CodedDiffraction, then skip phase 1:
    is_CDP = operation in {"CodedDiffraction", "codeddiffraction"}

    if selected == "all":
        phases = ["phase2", "phase3"] if is_CDP else ["phase1", "phase2", "phase3"]
    else:
        phases = [selected]
    
    if is_CDP and "phase1" in phases:
        raise ValueError(
            "phase 1 is intentionally skipped for CodedDiffraction with ShotNoise."
        )
    return phases

def main():
    args = parse_args()
    cfg = _prepare_config(args.config, args.phase)
    phases = _phases_to_run(cfg)
    _require_config_keys(cfg, phases)

    set_seed(int(cfg.experiments.seed))

    running = {
        "phase1": run_phase1,
        "phase2": run_phase2,
        "phase3": run_phase3
    }
    for phase in phases:
        print(f"\n Starting training phase {phase} for {cfg.experiments.operation} :)")
        running[phase](cfg)
        print(f"Training phase {phase} finished!")

if __name__ == "__main__":
    main()

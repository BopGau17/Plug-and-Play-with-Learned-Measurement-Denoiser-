import deepinv as dinv
import torch

from omegaconf import OmegaConf
import argparse
from pathlib import Path

# for running the training phases
from src.train.training_phases.phase1 import run_phase1
from src.train.training_phases.phase2 import run_phase2
from src.train.training_phases.phase3 import run_phase3 
from src.utils.gen_utils import set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = PROJECT_ROOT / "logs"
RUN_DIR = PROJECT_ROOT / "training_runs"

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", type=str, default=None, help="Path to the experiment the YAML configuration file")
    # define the global arguments:
    parser.add_argument("--phase", choices=["phase1", "phase2", "phase3", "all", "others", "test"], default="all",
                        help="Optionally override the phase specified in the configuration file.")

    return parser.parse_args()

def main():
    args = parse_args()

    cfg = OmegaConf.load(args.config)

    if args.phase is not None:
        cfg.training.phase = args.phase
    
    cfg.paths.project_root = str(Path.cwd())
    if not OmegaConf.select(cfg, "paths.output_dir"):
        cfg.paths.output_dir = "checkponts"
    
    if not OmegaConf.select(cfg, "execution.device"):
        cfg.execution.device = "cuda" if torch.cuda.is_available() else "cpu"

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

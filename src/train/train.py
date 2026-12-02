import deepinv as dinv
import torch
import argparse
from pathlib import Path

# for running the training phases
from .phase1 import run_phase1
from .phase2 import run_phase2
from .phase3 import run_phase3 
from .pure_denoise import run_denoising
from utils.gen_utils import set_seed
from .test_denoise import run_testing

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = PROJECT_ROOT / "logs"
RUN_DIR = PROJECT_ROOT / "training_runs"

def parse_args():
    parser = argparse.ArgumentParser()

    # define the global arguments:
    parser.add_argument("--phase", choices=["phase1", "phase2", "phase3", "all", "others", "test"], default="all")

    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out-dir", type=str, default="training_runs")

    # for building the models
    parser.add_argument("--nb", type=int, default=2, help="number of residual blocks in the DRUNet denoiser.")

    # define the arguments needed for training overall:
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--img-size-test", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-channels", type=int, default=3)
    parser.add_argument("--noise-mode", type=str, default="Poisson")
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--gain", type=float, default=1.0/50.0)
    parser.add_argument("--N0", type=float, default=4096.0)
    parser.add_argument("--mu", type=float, default=81.35858) # For details of the parameters of Noise distribution, see: https://www.nature.com/articles/s41597-021-00893-z
    parser.add_argument("--b", type=float, default=0.09)
    parser.add_argument("--mask-inpaint", type=float, default=0.5)
    parser.add_argument("--bias", type=float, default=0.0) # Bias to add to the dataset during training


    parser.add_argument("--operation", type=str, default="Deblurring")
    parser.add_argument("--base_dir", type=str, default = ".")
    parser.add_argument("--device", type =str, default="cuda")
    parser.add_argument("--n-train-images", type=int, default=360)
    parser.add_argument("--n-val-images", type=int, default=40)
    parser.add_argument("--n-test-images", type=int, default=68)
    parser.add_argument("--num-workers", type =int, default=0)
    parser.add_argument("--dataset-name", type=str, default="BSDS500")

    # For varying noise during training
    parser.add_argument("--vary-noise", action="store_true", default=False)
    parser.add_argument("--noise-gen-max", type=float, default=0.1)
    parser.add_argument("--noise-gen-min", type=float, default=0.01)

    # For the Superresolution task:
    parser.add_argument("--factor", type=int, default=2)

    # For the Deblurring task:
    parser.add_argument("--blur-type", choices=["gaussian_blur", "motion_blur", "uniform_blur", "preload"], default="gaussian_blur")
    parser.add_argument("--blur_kernel-idx", type=int, default=1) 
    parser.add_argument("--blur-kernel-size", type=int, default=25)
    parser.add_argument("--blur-sigma", type=float, default=1)

    # For the CT task:
    parser.add_argument("--num-angles", type=int, default=180)
    parser.add_argument("--num-angles-test", type=int, default=300)
    parser.add_argument("--num-subsample", type=int, default=10, help="number of angles to subsample during training for the CT task")
    parser.add_argument("--normalize-CT", action="store_true", default=False, help="whether to normalize the CT measurements or not")

    # For the CodedDiffraction task:
    parser.add_argument("--J", type=int, default=4, help="number of measurements for the coded diffraction task")
    parser.add_argument("--mask-type", type=str, default="random")

    # For the Ptychography task:
    parser.add_argument("--probe-radius", type=int, default=40, help="radius of the probe in pixels")
    parser.add_argument("--n-side", type=int, default=7, help="number of probes along one side of the square grid")
    parser.add_argument("--overlap-target", type=float, default=0.38, help="target overlap between adjacent probes") 
    #parser.add_argument("--save-to-wandb", action="store_true", default=True)

    # define the arguments needed for training phase 1:
    parser.add_argument("--lr-p1", type=float, default=2e-4)
    parser.add_argument("--weight-decay-p1", type=float, default=1e-8)
    parser.add_argument("--epoch-p1", type=int, default=100)
    parser.add_argument("--epoch-step-p1", type=int, default=1)
    parser.add_argument("--gamma-p1", type=float, default=0.99975)

    # define the arguments needed for training phase 2:
    parser.add_argument("--warmup-phase1", action="store_true", default=False) # Whether we want to load the ckpts from phase 1 or not.
    parser.add_argument("--lr-p2", type=float, default=2e-4)
    parser.add_argument("--weight-decay-p2", type=float, default=1e-8)
    parser.add_argument("--epoch-p2", type=int, default=100)
    parser.add_argument("--epoch-step-p2", type=int, default=1)
    parser.add_argument("--gamma-p2", type=float, default=0.99975)
    parser.add_argument("--use-bias", action="store_true", default=False)
    #parser.add_argument("--p1-ckpt", type=str, default="ckp_best.path.tar")

    # define the arguments needed for training phase 3:
    parser.add_argument("--warmup-phase2", action="store_true", default=False) # Whether we want to load the ckpts from phase 2 or not.
    parser.add_argument("--lr-p3", type=float, default=2e-4)
    parser.add_argument("--weight-decay-p3", type=float, default=1e-8)
    parser.add_argument("--epoch-p3", type=int, default=50)
    parser.add_argument("--epoch-step-p3", type=int, default=1)
    parser.add_argument("--gamma-p3", type=float, default=0.99975)
    parser.add_argument("--num-subit-p3", type=int, default=20)
    parser.add_argument("--mu-p3", type=float, default=5e-4)
    parser.add_argument("--eps-tol-p3", type=float, default=.1)
    parser.add_argument("--tol-p3", type=float, default=1e-5)
    parser.add_argument("--alpha-p3", type=float, default=1.0) # scaling factor of the Jacobian loss in phase 3

    # shared parameters all phases
    parser.add_argument("--min-noise", type=float, default=0.0)
    parser.add_argument("--max-noise", type=float, default=0.075)
    parser.add_argument("--noise-step", type=float, default=0.005)

    # parameters for solver of PhaseRetrieval task
    parser.add_argument("--beta", type=float, default=0.5) # for RRR algorithm, see the paper: https://arxiv.org/pdf/1911.13179, page 9

    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    args.base_dir = Path(args.base_dir)
    args.out_dir = Path(args.out_dir)

    if args.phase in ["phase1", "all"]:
        run_phase1(args)
    if args.phase in ["phase2", "all"]:
        run_phase2(args)
    if args.phase in ["phase3", "all"]:
        run_phase3(args)
    if args.phase == "others":
        run_denoising(args)
    if args.phase == "test":
        run_testing(args)

if __name__ == "__main__":
    main()

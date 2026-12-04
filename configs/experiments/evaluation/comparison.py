import deepinv as dinv
import torch
import argparse
from pathlib import Path
import OmegaConf

# for running the training phases
from .run_compare_MADMM import run_comparison_ADMM, run_comparison_conventional, run_comparison_IDBP, run_comparison_Rician
from compare.sub_optim import sub_optim
from utils.gen_utils import set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = PROJECT_ROOT / "logs"
RUN_DIR = PROJECT_ROOT / "training_runs"

def parse_args():
    parser = argparse.ArgumentParser()

    # define the global arguments:
    parser.add_argument("--seed", type=int, default=17) # It's my birthday :> 
    parser.add_argument("--out-dir", type=str, default="compare_runs")
    parser.add_argument("--method", type=str, default="MADMM")
    parser.add_argument("--use-model", type=str, default="p2")
    parser.add_argument("--mu-p3", type=float, default=1e-3)
    parser.add_argument("--vary-noise", action="store_true", default=False, help="varying noise level in measurement generation")

    # define the arguments needed overall:
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--img-size-test", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-channels", type=int, default=3)
    parser.add_argument("--noise-mode", type=str, default="Poisson")
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--gain", type=float, default=40)
    parser.add_argument("--N0", type=float, default=4096.0)
    parser.add_argument("--mu", type=float, default=81.35858)
    parser.add_argument("--denoiser", type=str, default="GSDRUNet")
    parser.add_argument("--nb", type=int, default=2, help="number of residual blocks for the GSDRUNet denoiser")

    # For the Superresolution task:
    parser.add_argument("--factor", type=int, default=2)

    # For the Deblurring task:
    parser.add_argument("--blur-type", choices=["gaussian_blur", "motion_blur", "uniform_blur", "preload"], default="gaussian_blur")
    parser.add_argument("--blur-kernel-idx", type=int, default=1) 
    parser.add_argument("--blur-kernel-size", type=int, default=25)
    parser.add_argument("--blur-sigma", type=float, default=1.6)

    # For the CT task:
    parser.add_argument("--num-angles", type=int, default=180)
    parser.add_argument("--num-angles-test", type=int, default=300)
    parser.add_argument("--num-subsample", type=int, default=180, help="number of angles to subsample during training for the CT task")
    parser.add_argument("--normalize-CT", action="store_true", default=False, help="whether to normalize the CT measurements or not")

    # For the CodedDiffraction task:
    parser.add_argument("--J", type=int, default=4, help="number of measurements for the coded diffraction task")

    parser.add_argument("--operation", type=str, default="Deblurring")
    parser.add_argument("--compare-init", action="store_true", default=False) # Whether we want to compare the initialization of the ADMM or not

    parser.add_argument("--base_dir", type=Path, default = Path("."))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n-train-images", type=int, default=360)
    parser.add_argument("--n-val-images", type=int, default=40)
    parser.add_argument("--n-test-images", type=int, default=68)
    parser.add_argument("--num-workers", type =int, default=0)
    parser.add_argument("--dataset-name", type=str, default="BSDS500")

    # For the fine-tuning phase of ADMM parameters:
    parser.add_argument("--scale1-range", type=float, nargs=3, default=[1e-2, 3e-1, 2e-2]) # start, end, num_points
    parser.add_argument("--sigma1-range", type=float, nargs=3, default=[1e-2, 1e-1, 0.01]) # start, end, num_points
    parser.add_argument("--tune-prior-mode", choices=["Tikhonov", "TV", "Wavelet", "pretrained"], default="Tikhonov") # For the fine_tuning only!
    parser.add_argument("--tune-prior-init", choices=["Tikhonov", "TV"], default="Tikhonov") # For the fine_tuning only!
    parser.add_argument("--scale2-range", type=float, nargs=3, default=[1e-2, 3e-1, 2e-2]) # start, end, num_points
    parser.add_argument("--sigma2-range", type=float, nargs=3, default=[1e-2, 1e-1, 0.01]) # start, end, num_points
    parser.add_argument("--alpha-range", type=float, nargs=3, default=[1e-4, 1e-2, 5e-4]) # start, end, num_points
    parser.add_argument("--tol", type=float, default=1e-5) # tolerance for early stopping of the ADMM run


    # If we used other initialization type, we fixed this as this serves only as a warm-up phase for the ADMM, so we don't need to be too careful about the choice of this parameter.
    parser.add_argument("--alpha-init", type=float, default=5e-4)
    parser.add_argument("--prior-init", choices=["Tikhonov", "TV", None], default="Tikhonov") # For the sub_optim run in the actual comparison run
    parser.add_argument("--num-iter-init", type=int, default=1000)

    # Note that this init_mode will be used through-out the whole process. Below are the parameters for the actual ADMM run
    parser.add_argument("--init-mode", choices=["A_adjoint", "Gaussian", "Poisson", "Random"], default = "A_adjoint")
    parser.add_argument("--prior-mode", choices=["Tikhonov", "TV", "Wavelet", "pretrained"], default="Tikhonov") # For the ADMM run
    parser.add_argument("--num-iter", type=int, default=2000)
    parser.add_argument("--num-subit", type=int, default=5)

    # Parameter for IDBP
    parser.add_argument("--delta-range", type=float, nargs=3, default=[1,5,1])
    parser.add_argument("--epsilon-range", type=float, nargs=3, default=[9e-5, 3e-3, 2.5e-4])
    parser.add_argument("--idbp-max-iter-ft", type=int, default=100)
    parser.add_argument("--idbp-max-iter", type=int, default=500)
    parser.add_argument("--idbp-delta-step", type=float, default=1)

    # Parameter for fine-tuning conventional methods
    parser.add_argument("--conv-max-iter-ft", type=int, default=1000)
    parser.add_argument("--stepsize-range", type = float, nargs=3, default=[0.05, 0.5, 0.05])
    parser.add_argument("--lambda-range", type=float, nargs=3, default=[1e-2, 1e-1, 1e-2])
    parser.add_argument("--noise-lvl-range", type=float, nargs=3, default=[1e-2, 5e-2, 0.01])

    # Parameter for the actual run of conventional methods
    parser.add_argument("--denoised-init", action="store_true", default=False, help="Whether to use the denoised initialization for the conventional methods or not")
    parser.add_argument("--iteration-type", type=str, default="ADMM")
    parser.add_argument("--fidelity-mode", choices=["L2", "Poisson", "LogPoisson"], default="L2")
    parser.add_argument("--conv-prior-mode", choices=["Tikhonov", "TV", "Wavelet", "pretrained"], default="Tikhonov")
    parser.add_argument("--pretrained-type", choices=["RED", "PnP"], default="PnP")
    parser.add_argument("--conv-max-iter", type=int, default=2000)
    parser.add_argument("--g-first", action="store_true", default=False) # This variable will be shared in both fine-tune and actual run-stage
    
    # For the Rician+TV method, we will need to define the parameters for the actual run of this method, so to be careful i split them
    parser.add_argument("--rician-max-iter", type=int, default=2000)
    parser.add_argument("--rician-num-subit", type=int, default=5)

    return parser.parse_args()


def main():
    args = parse_args()
    cfg = OmegaConf.loads(args.config)

    set_seed(cfg.experiments.seed)  

    if args.method == "MADMM":
        run_comparison_ADMM(args)
    elif args.method == "variational":
        run_comparison_conventional(args)
    elif args.method == "IDBP":
        run_comparison_IDBP(args)
    elif args.method == "RicianTV":
        run_comparison_Rician(args)
    else:
        raise NotImplementedError(f"Method {args.method} not implemented yet")
    
if __name__ == "__main__":
    main()
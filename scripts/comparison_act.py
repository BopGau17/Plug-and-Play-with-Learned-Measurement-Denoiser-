import deepinv as dinv
import torch 
import numpy as np
from torch.utils.data import DataLoader 
from deepinv.models.utils import get_weights_url, load_state_dict_from_url
from pathlib import Path
import shutil
import time

from src.algorithms.MPnP import ADMM
from src.algorithms.RicianTV import (
    RicianTV, 
    find_best_param_rician,
    best_alpha_eval)
from src.algorithms.ADMM import Poisson_ADMM

from src.utils.MPnP_finetune import (
    find_best_param_1,
    find_best_param_2,
    find_best_param_alpha)

from src.utils.Finetune import (
    find_best_parameter_lambd,
    find_best_parameter_noise,
    best_model_eval_lamb,
    best_model_eval_noise,
    find_best_delta,
    find_best_epsilon, 
    find_best_parameter_noise_BPnP,
    best_model_eval_noise_BPnP,
    sub_find_best_sigma)

from src.algorithms.IDBP import IDBP, Autotuned_IDBP
from src.utils.metrics import LPIPS
from src.models import build_models as bms
from src.models.checkpoints import load_phase2_model, load_phase3_model
from src.data.data import build_base_data, build_noise_model, build_transforms, CDC

from src.utils.Finetune import sub_find_best_sigma
from src.data.data import DenoisedMeasurementDataset
from src.data import data

from src.algorithms.MPnP import ADMM_CD
from src.algorithms.ADMM import tune_reg_CD, test_CD
from src.algorithms.AmplitudeFlow import tune_WF, test_WF

p_loss = dinv.metric.PSNR(reduction=None)
ssim = dinv.metric.SSIM(reduction=None)


# --- Helper functions ----
def _nested_config_value(args, section, key, default=None):
    r"""
    Read a flat argparse attribute OR a nested config value.
    """

    value = getattr(args, key, None)
    if value is not None:
        return value
    section_value = getattr(args, section, None)
    if section_value is not None:
        if isinstance(section_value, dict):
            return section_value.get(key, default)
        return getattr(section_value, key, default)
    paths = getattr(args, "paths", None)
    if section == "paths" and paths is not None:
        if isinstance(paths, dict):
            return paths.get(key, default)
        return getattr(paths, key, default)
    return default


def _format_mu_tag(mu):
    r"""
    Return a stable directory label, e.g. 1e-3 or 1e-4.
    """

    value = float(mu)
    if value <= 0:
        raise ValueError(f"mu_p3 must be > 0, got {mu!r}.")
    return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def _get_checkpoint_root(args):
    r"""
    Resolve exactly one checkpoint source; never fall back between sources.
    """

    source = _nested_config_value(args, "model", "checkpoint_source", "user")
    source = str(source).strip().lower()

    # ---- If the person using this repo want to train the model themselves ----
    if source == "user":
        configured_root = (
            _nested_config_value(args, "paths", "ckpt_root")
            or getattr(args, "user_checkpoint_root", None)
            or getattr(args, "ckpt_root", None)
        )
        if configured_root is None:
            base_dir = _nested_config_value(args, "paths", "base_dir", Path("."))
            configured_root = Path(base_dir) / "training_runs"
    
    # ---- If the person using this repo want to use my pretrained checkpoints ----
    elif source == "pretrained":
        configured_root = (
            _nested_config_value(args, "model", "pretrained_root")
            or getattr(args, "pretrained_root", None)
        )
        if configured_root is None:
            base_dir = _nested_config_value(args, "paths", "base_dir", Path("."))
            configured_root = Path(base_dir) / "pretrained_models"
    else:
        raise ValueError(
            f"Unknown checkpoint_source {source!r}. Expected 'user' or 'pretrained'."
        )

    root = Path(configured_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            f"The selected {source!r} checkpoint root does NOT exist: {root}"
        )
    print(f"Checkpoint source: {source} | root: {root}", flush=True)
    return source, root


def _find_phase2_checkpoint(checkpoint_root, dataset_name, operation):
    r"""
    Find the latest phase 2 best checkpoint in the training directory layout.
    Phase 2 save ckpt using timestamps.
    """

    phase2_dir = (
        Path(checkpoint_root) / "phase2" / str(dataset_name)
        / str(operation) / "ckpts"
    )
    if not phase2_dir.is_dir():
        raise FileNotFoundError(
            f"Phase 2 checkpoint directory not found: {phase2_dir}"
        )

    candidates = list(phase2_dir.glob("ckp_best.pth.tar"))
    candidates.extend(phase2_dir.glob("*/ckp_best.pth.tar"))
    if not candidates:
        raise FileNotFoundError(
            "No phase-2 ckp_best.pth.tar was found."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _find_phase3_checkpoint(checkpoint_root, operation, mu_p3):
    r"""
    Find the final combined Phase 3 checkpoint for the requested mu_p3.
    Phase 3 save checkpoints with the regularization parameters logic.
    """

    if str(operation).lower() != "deblurring":
        raise ValueError(
            "Author-provided Phase 3 checkpoints are available only for Deblurring. "
            f"Received operation={operation!r}. Use Phase 2 or train a Phase 3 model."
        )
    if mu_p3 is None:
        raise ValueError("mu_p3 must be specified when use_model='p3'.")

    mu_value = float(mu_p3)
    tag = _format_mu_tag(mu_value)

    phase3_dir = Path(checkpoint_root) / "phase3" / str(operation) / f"mu_{tag}"
    checkpoint = phase3_dir / "best_models" / "best_models.pth.tar"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Phase-3 checkpoint for mu_p3={mu_value:g} not found: {checkpoint}. "
            "Expected the 'mu-specific' directory (for example, mu_1e-3 or mu_1e-4)."
        )
    return checkpoint

def _find_pure_denoising_checkpoint(checkpoint_root, operation):
    r"""
    Find the best pure-denoising DRUNet checkpoint for an operation.
    """

    root = Path(checkpoint_root)

    # ---- either train or use pretrained ----

    pure_denoising_dirs = [
        root / "pure_denoising" / str(operation) / "ckpts",
        root / "training_runs" / "pure_denoising" / str(operation) / "ckpts",
    ]

    candidates = []
    searched_dirs = []
    for pure_denoising_dir in pure_denoising_dirs:
        searched_dirs.append(pure_denoising_dir)
        if not pure_denoising_dir.is_dir():
            continue

        candidates.extend(pure_denoising_dir.glob("ckp_best.pth.tar"))
        candidates.extend(pure_denoising_dir.glob("*/ckp_best.pth.tar"))

    if not candidates:
        searched = "\\n".join(f"  - {directory}" for directory in searched_dirs)
        raise FileNotFoundError(
            "No pure-denoising ckp_best.pth.tar was found. Searched:\\n"
            f"{searched}\\nExpected a checkpoint directly in a ckpts/ "
            "directory or one level below it."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)

def _load_pure_denoiser_init(args):
    r"""
    Load pure-denoising DRUNet from the selected user/pretrained source.
    """

    source, checkpoint_root = _get_checkpoint_root(args)

    operation = getattr(args, "operation", None)
    
    if operation is None:
        operation = _nested_config_value(args, "experiments", "operation")
    if operation is None:
        raise ValueError(
            "The evaluation configuration must define experiments.operation."
        )

    device = getattr(args, "device", None)
    if device is None:
        device = _nested_config_value(args, "execution", "device", "cpu")

    n_channels = getattr(args, "n_channels", None)
    if n_channels is None:
        n_channels = _nested_config_value(args, "datasets", "n_channels")
    if n_channels is None:
        raise ValueError("n_channels must be defined to construct the DRUNet.")

    nb = getattr(args, "nb", None)
    if nb is None:
        nb = _nested_config_value(args, "model", "nb")
    if nb is None:
        raise ValueError("model.nb must be defined to construct the DRUNet.")

    checkpoint_file = _find_pure_denoising_checkpoint(
        checkpoint_root, operation
    )
    print(
        f"Loading pure-denoising checkpoint ({source}): {checkpoint_file}",
        flush=True,
    )

    denoiser_init = dinv.models.DRUNet(
        in_channels=int(n_channels),
        out_channels=int(n_channels),
        nc=(32, 64, 128, 256),
        nb=int(nb),
        device=device,
        pretrained=None,
    )
    state = torch.load(
        checkpoint_file, map_location=device, weights_only=True
    )
    if not isinstance(state, dict) or "state_dict" not in state:
        raise KeyError(
            f"Pure-denoising checkpoint {checkpoint_file} must contain "
            "a 'state_dict' entry."
        )

    denoiser_init.load_state_dict(state["state_dict"], strict=True)
    denoiser_init.eval()
    return denoiser_init


def _load_measurement_model(args, model):
    r"""
    Load the learned measurement denoiser from the selected checkpoint source.
    This will save some times define all of loading in each comparison subfunctions.
    """

    source, checkpoint_root = _get_checkpoint_root(args)
    phase = str(_nested_config_value(args, "model", "use_model", "p2")).lower()
    device = getattr(args, "device", None)
    if device is None:
        device = _nested_config_value(args, "execution", "device", "cpu")
    operation = getattr(args, "operation", None)
    if operation is None:
        operation = _nested_config_value(args, "experiments", "operation")
    if operation is None:
        raise ValueError("The evaluation configuration must define experiments.operation.")

    if phase == "p2":
        dataset_name = _nested_config_value(args, "datasets", "dataset_name", "DIV2K")
        checkpoint_file = _find_phase2_checkpoint(
            checkpoint_root, dataset_name, operation
        )
        print(f"Loading Phase 2 checkpoint ({source}): {checkpoint_file}", flush=True)
        state = torch.load(checkpoint_file, map_location=device, weights_only=True)
        if not isinstance(state, dict) or "state_dict" not in state:
            raise KeyError(
                f"Phase 2 checkpoint {checkpoint_file} must contain a 'state_dict' entry."
            )
        model_state = state["state_dict"]

    elif phase == "p3":
        mu_p3 = _nested_config_value(args, "model", "mu_p3")
        if mu_p3 is None:
            mu_p3 = getattr(args, "mu_p3", None)
        if mu_p3 is None:
            raise ValueError("mu_p3 must be specified when use_model='p3'.")
        if source == "pretrained" and float(mu_p3) not in (1e-3, 1e-4):
            raise ValueError(
                "Pretrained Phase 3 checkpoints are available only for "
                "mu_p3=1e-3 and mu_p3=1e-4."
            )
        checkpoint_file = _find_phase3_checkpoint(
            checkpoint_root, operation, mu_p3
        )
        print(f"Loading Phase 3 checkpoint ({source}): {checkpoint_file}", flush=True)
        state = torch.load(checkpoint_file, map_location=device, weights_only=True)
        scaled = bool(_nested_config_value(args, "model", "scaled_p3", False))
        model_key = "best_model_p3_scaled" if scaled else "best_model_p3"
        if not isinstance(state, dict) or model_key not in state:
            raise KeyError(
                f"Phase 3 checkpoint {checkpoint_file} does not contain {model_key!r}."
            )
        model_state = state[model_key]

    else:
        raise ValueError(
            f"Unknown use_model {phase!r}. Expected 'p2' or 'p3'.")

    model.load_state_dict(model_state, strict=True)
    return model


def comparison(args, alpha, sigma1, scale1, sigma2, scale2, test_dataloader, physics, model,
                       save_dir, p2 = None, regularized=True, plot_results=False, 
                       x0_compare=True, example_dataloader=None, denoiser = None):
    r"""
        In this comparision we run the PnP-ADMM without any regularization first for a given initialization type
        current init_mode type include "A_adjoint", "Gaussian", "Poisson", "Random". The saving direction must now be directly given as an argument
        This function will output the averaged PSNR on test set and the reconstructions of measurements in test set
        For plotting purposes, an example dataloader can be provided

        :param alpha_init float | torch.tensor: optional regularization strength for initialization with reconstruction from variational methods
    """
    lpips = LPIPS(net_type='alex', device= args.device)
   # all_reconstructions = []
    all_psnr = []
    all_ssim = []
    all_lpips = []

    no_learnings_psnr = []
    no_learnings_ssim = []
    no_learnings_lpips = []
    
    
    total_psnr = 0.0
    total_ssim = 0.0
    total_lpips = 0.0
    all_error = []


    SAVE_DIR = save_dir 
    SAVE_DIR.mkdir(parents=True, exist_ok = True)

    with torch.no_grad(): # Just to be safe
        for batch_idx, batch in enumerate(test_dataloader):
            xt_batch, y_batch = batch
            xt_batch = xt_batch.to(args.device)
            y_batch = y_batch.to(args.device)
            
            # For the no learning method, we consider the reconstruction with adjoint operator
            no_learnings_psnr.append(p_loss(physics.A_adjoint(y_batch), xt_batch).item())
            no_learnings_ssim.append(ssim(physics.A_adjoint(y_batch), xt_batch).item())
            
            # Initialization
            x0 = physics.A_adjoint(y_batch) 
            rec_batch, constr_err_batch, error_batch, psnr_batch = ADMM(args, x0=x0, y_m=y_batch, num_iter=args.num_iter, num_subit=args.num_subit, alpha=alpha, sigma1=sigma1, model=model,
                                                                prior_mode=args.prior_mode, scale=scale1, physics = physics, scale2 = scale2, sigma2=sigma2,
                                                                verbose = False,xt = xt_batch, regularized = regularized, denoiser = denoiser)
            ssim_batch = ssim(rec_batch, xt_batch).item()
            psnr_batch = p_loss(rec_batch, xt_batch).item()

           
            if args.n_channels == 1:
                # If we are dealing with grayscaled images, then we simply repeat the channels into three channels and feed it to the LPIPS metric
                rec_rep = rec_batch.repeat(1, 3, 1, 1).to(args.device)
                x_batch_rep = xt_batch.repeat(1, 3, 1, 1).to(args.device)
                no_learnings_batch_rep = physics.A_adjoint(y_batch).repeat(1, 3, 1, 1).to(args.device)
            else:
                rec_rep = rec_batch
                x_batch_rep = xt_batch
                y_batch_rep = y_batch
                no_learnings_batch_rep = physics.A_adjoint(y_batch)

            lpips_batch = lpips(x_batch_rep, rec_rep).item()
            total_lpips += lpips_batch

            no_learnings_lpips.append(lpips(x_batch_rep, no_learnings_batch_rep).item())

            save_path = SAVE_DIR / f"recon_{batch_idx:04d}.pt"

            torch.save(rec_batch.detach().cpu(), save_path)

            all_psnr.append(psnr_batch)
            all_ssim.append(ssim_batch)
            all_lpips.append(lpips_batch)
            all_error.append(error_batch) # Note that the error per batches are PNSR 
            
        # ---- Now save the errors for later use ----
        all_error_tensor = torch.stack(all_error)
        save_dir_error = SAVE_DIR / "Error"
        save_dir_error.mkdir(parents=True, exist_ok=True)
        save_path_error = save_dir_error/ "error_verlauf.pt"
        torch.save(all_error_tensor, save_path_error)

        final_psnr = torch.tensor(all_psnr)
        final_ssim = torch.tensor(all_ssim)
        final_lpips = torch.tensor(all_lpips)
        no_learnings_psnr = torch.tensor(no_learnings_psnr)
        no_learnings_ssim = torch.tensor(no_learnings_ssim)
        no_learnings_lpips = torch.tensor(no_learnings_lpips)

        # ---- Compute the statistics ----
        average_psnr = final_psnr.mean().item()
        std_psnr = final_psnr.std().item()
        average_ssim = final_ssim.mean().item()
        std_ssim = final_ssim.std().item()
        average_lpips = final_lpips.mean().item()
        std_lpips = final_lpips.std().item()    

        # ---- averaged PSNR, SSIM of no learning reconstructions ----
        average_no_psnr = no_learnings_psnr.mean().item()
        std_no_psnr = no_learnings_psnr.std().item()
        average_no_ssim = no_learnings_ssim.mean().item()
        std_no_ssim = no_learnings_ssim.std().item()
        average_no_lpips = no_learnings_lpips.mean().item()
        std_no_lpips = no_learnings_lpips.std().item()

    if plot_results and example_dataloader is not None:
        for batch_idx, batch in enumerate(example_dataloader):
            x_plt, y_plt = batch
            x_plt = x_plt.to(args.device)
            y_plt = y_plt.to(args.device)

            x0_plt = physics.A_adjoint(y_plt) 
            x_rec_plt, constr_err_plt, error_plt, psnr_plt = ADMM(x0_plt, y_plt, args.num_iter, args.num_subit, alpha = alpha,
                                                                 prior_mode=args.prior_mode, scale=scale1, physics = physics, p2=scale2, sigma2=sigma2,
                                                                verbose = False,xt = x_plt, regularized = regularized, denoiser = denoiser)
        
        

        if x0_compare:
            to_plot = {"Ground truth": x_plt,
             "Measurement": y_plt,
             "Initialization": x0_plt,
             "Reconstruction": x_rec_plt}
            subtitles = [
               "PSNR",
               f"{p_loss(y_plt, x_plt).item():.2f} dB",
               f"{p_loss(x0_plt, x_plt).item():.2f} dB", 
               f"{psnr_plt.item():.2f} dB"]
        else: 
            to_plot = {"Ground truth": x_plt,
             "Measurement": y_plt,
             "Reconstruction": x_rec_plt}
            subtitles = [
               "PSNR",
               f"{p_loss(y_plt, x_plt).item():.2f} dB",
               f"{psnr_plt.item():.2f} dB"]

        dinv.utils.plot(
            to_plot, 
            subtitles = subtitles,
            figsize = (10,6),
            plot_inset=True,
            extract_loc=(0.25, 0.25), extract_size=0.25,
            inset_loc=(.75, .75),
            inset_size=0.4, tight = False     
        )

    print(f"Prior type {args.prior_mode} | PSNR no learning {average_no_psnr:.4f} +- {std_no_psnr:.4f} dB | SSIM no learning {average_no_ssim:.4f} +- {std_no_ssim:.4f} \n PSNR {average_psnr:.4f} +- {std_psnr:.4f} dB | SSIM {average_ssim:.4f} +- {std_ssim:.4f} \n LPIPS {average_lpips:.4f} +- {std_lpips:.4f} \n LPIPS no learning {average_no_lpips:.4f} +- {std_no_lpips:.4f}‚")

    return { "Average PSNR": average_psnr, "Std PNSR": std_psnr,
             "Average SSIM": average_ssim, "Std SSIM": std_ssim,
             "Average LPIPS": average_lpips, "Std LPIPS": std_lpips,
             "Average no learning PSNR": average_no_psnr, "Std no learning PSNR": std_no_psnr,
             "Average no learning SSIM": average_no_ssim, "Std no learning SSIM": std_no_ssim,
             "Average no learning LPIPS": average_no_lpips, "Std no learning LPIPS": std_no_lpips}



# ---- For Poisson methods ----
def comparision_Poisson(args, alpha, num_iter, num_subit, physics, bkg,
                             test_dataloader, save_dir=None, regularized=True,plot_results=False, example_dataloader=None):
    r"""
        In this comparision we run the PnP-ADMM without any regularization first for a given initialization type
        current init_mode type include "A_adjoint", "Gaussian", "Poisson", "Random". The saving direction is initialized with init_mode and operation, which can be changed
        This function will output the averaged PSNR on test set and the reconstructions of measurements in test set
        For plotting purposes, an example dataloader can be provided

        :param alpha_init float | torch.tensor: optional regularization strength for initialization with reconstruction from variational methods
    """
    all_psnr = []
    all_ssim = []
    total_psnr = 0.0
    total_ssim = 0.0

    with torch.no_grad(): # Just to be safe
        for batch_idx, batch in enumerate(test_dataloader):
            xt_batch, y_batch = batch
            xt_batch = xt_batch.to(args.device)
            y_batch = y_batch.to(args.device)

            # Initialization
            x0 = physics.A_adjoint(y_batch)
            rec_batch, error_batch = Poisson_ADMM(args, x0=x0, y=y_batch, num_iter=num_iter,
                                                                    num_subit=num_subit, physics=physics, bkg = bkg, 
                                                                    early_stop =True, verbose = False,xt = xt_batch, tol=5e-6,
                                                                    prior_mode=args.conv_prior_mode, alpha=alpha ,regularized = regularized, denoiser = None)
            psnr_batch = p_loss(rec_batch, xt_batch).item()
            ssim_batch = ssim(rec_batch, xt_batch).item()
            print(f"{batch_idx:.1f}-th image with PSNR {psnr_batch}")
            total_psnr += psnr_batch
            total_ssim += ssim_batch
            all_psnr.append(psnr_batch)
            all_ssim.append(ssim_batch)

        final_psnr = torch.tensor(all_psnr)
        final_ssim = torch.tensor(all_ssim)

        # ---- Compute the statistics ----
        average_psnr = final_psnr.mean().item()
        std_psnr = final_psnr.std().item()
        average_ssim = final_ssim.mean().item()
        std_ssim = final_ssim.std().item()

    print(f" SSIM {average_ssim:.3f} +- {std_ssim:.3f} \n PSNR {average_psnr:.3f} +- {std_psnr:.3f} dB")
    return average_psnr, std_psnr


def build_denoiser(args):
    r"""
        This function allows us to download the pretrained GSDRUnet weights. This is cautious since the download function of `deepinv` is currently buggy for grey-scaled images
        Note that all the pretrained networks were NOT pretrained with other activation functions other then ReLU, initialize them with other act_modes will DEFINITELY break everything... (I found out by trial! :<)
    """
    if args.denoiser == "GSDRUNet":
        if args.n_channels == 1:
            # ---- This is a very NAIVE safe guard, because the current checkpoints of deepinv has (maybe unintentionally) wrong keys regarding PSNR ----
            file_name = "GSDRUNet_grayscale_torch.ckpt"
            url = get_weights_url(model_name="gradientstep", file_name=file_name)
            
            denoiser = dinv.models.GSDRUNet(in_channels=1, out_channels=1, device=args.device, pretrained=None)
            ckpt = torch.hub.load_state_dict_from_url(url, map_location=args.device)
            state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

            # remove non-weight entries that break strict loading
            state = {k: v for k, v in state.items()
            if k not in {
             "train_PSNR.data_range",
             "val_PSNR.data_range",
             "train_teacher_PSNR.data_range",
            }}

            missing, unexpected = denoiser.load_state_dict(state, strict=False)
            denoiser.eval()
            return denoiser
        elif args.n_channels == 3:
            denoiser_gs = dinv.models.GSDRUNet(pretrained ="download", device=args.device)
            return denoiser_gs
    
    elif args.denoiser == "BM3D":
        denoiser_bm3d = dinv.models.BM3D(device =args.device)
        return denoiser_bm3d
    elif args.denoiser == "DRUNet":
        denoiser_drunet = dinv.models.DRUNet(in_channels=args.n_channels, out_channels=args.n_channels,
                                            pretrained="download", device=args.device)
        return denoiser_drunet
    elif args.denoiser == "SCUNet":
        denoiser_scunet = dinv.models.SCUNet(in_nc = args.n_channels, input_resolution = args.img_size, pretrained="download", device=args.device)
        return denoiser_scunet
    

def build_prior(args):
    if args.conv_prior_mode == "Tikhonov":
        return dinv.optim.Tikhonov()
    elif args.conv_prior_mode == "TV":
        return dinv.optim.TVPrior(n_it_max=100)
    elif args.conv_prior_mode == "Wavelet":
        return dinv.optim.WaveletPrior(wv='bior4.4')
    elif args.conv_prior_mode == "pretrained":
        denoiser = build_denoiser(args)
        if args.pretrained_type == "RED":
            return dinv.optim.RED(denoiser.to(args.device))
        elif args.pretrained_type == "PnP":
            return dinv.optim.PnP(denoiser.to(args.device))
    else:        
        raise NotImplementedError(f"Prior mode {args.conv_prior_mode} not implemented yet.")
    
def build_data_fidelity(args):
    if args.fidelity_mode == "L2":
        return dinv.optim.L2()
    elif args.fidelity_mode == "Poisson":
        return dinv.optim.PoissonLikelihood(bkg = 1e-12)
    elif args.fidelity_mode == "LogPoisson":
        return dinv.optim.LogPoissonLikelihood()
    else:
        raise NotImplementedError(f"Fidelity mode {args.fidelity_mode} not implemented yet.")
    

# ---- Comparison with ADMM ----
def run_comparison_ADMM(args):

    # ---- Building data block ----
    kernel = data.build_kernel(args)

    noise_param = args.sigma if args.noise_mode in ["Gaussian", "Rician"] else args.gain if args.noise_mode == "Poisson" else args.N0

    if args.operation == "Deblurring":
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.blur_type}" / args.method).resolve()
    elif args.operation == "Superresolution":
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.factor}" / args.method).resolve()
    elif args.operation == "CT":
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.num_angles}_Angles" / args.method).resolve()
    else:
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / args.method).resolve()


    data_dict = data.build_data_measurement(args, phase = "phase2", apply_A=False, save_dir=save_dir_data)
    print(f"Testing method {args.method} with {args.prior_mode} Prior with MADMM for {args.operation} task with {args.noise_mode} of noise level {noise_param:.3f}")

    our_model = bms.build_final_model(args, args.n_channels) 

    # ---- load best model ----
    our_model = _load_measurement_model(args, our_model)


    # Since we mainly used GSDRUNet, we simply download it the pretrained models from the torch server
    if args.prior_mode == 'pretrained':
        denoiser = build_denoiser(args).to(args.device)
    else:
        denoiser = None

    # after having the best scales and noise for the first denoiser, if we are using pretrained denoiser, then we must also tune it as well
    if args.prior_mode == "pretrained":
        scale1_range = np.arange(*args.scale1_range)
        sigma1_range = np.arange(*args.sigma1_range)
        scale2_range = np.arange(*args.scale2_range)
        sigma2_range = np.arange(*args.sigma2_range)

        # Now fine-tune the parameters of the measurement denoiser and the pretrained denoiser on the validation set TOGETHER
        best_scale1, best_sigma1, best_scale2, best_sigma2 = find_best_param_2(args, num_iter = args.num_iter, num_subit=args.num_subit, val_dataloader=data_dict['val_dataloader'],
                                                      physics=data_dict['physics_eval'], scale2_range=scale2_range, sigma2_range=sigma2_range, scale1_range=scale1_range, sigma1_range=sigma1_range,
                                                       denoiser = denoiser,  our_model=our_model)
        best_alpha = None  
    else:
        # Fine-tuning the parameters: scale and sigma for ADMM (if we use pretrained denoiser instead of fixed object prior
        scale1_range = np.arange(*args.scale1_range)
        sigma1_range = np.arange(*args.sigma1_range)
        #best_scale1, best_sigma1 = find_best_param_1(args, data_dict['val_dataloader'], data_dict['physics_eval'], scale1_range, sigma1_range, our_model=our_model)
        alpha_range = np.arange(*args.alpha_range)
        best_alpha, best_scale1, best_sigma1 = find_best_param_alpha(args=args, val_dataloader=data_dict['val_dataloader'], scale1_range=scale1_range,
                                         sigma1_range=sigma1_range, physics=data_dict['physics_eval'], alpha_range=alpha_range, our_model=our_model)
        best_sigma2 = None
        best_scale2 = None

    # We now generate comparison on the model
    if args.compare_init:
        save_dir_results = (args.base_dir / "compare_runs" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / "compare_init" / f"Method_MADMM_{args.prior_mode}").resolve()
    else:
        save_dir_results = (args.base_dir / "compare_runs" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" /  f"Method_MADMM_{args.prior_mode}").resolve()


    save_dir_results = save_dir_results / getattr(args, "run_label", "default")
    results = comparison(args, alpha=best_alpha, scale1=best_scale1, sigma1 = best_sigma1, scale2=best_scale2, sigma2=best_sigma2,
                               test_dataloader=data_dict['test_dataloader'], physics=data_dict['physics_eval'], save_dir=save_dir_results,model=our_model,
                                regularized=True, plot_results=False, x0_compare=False, example_dataloader=data_dict['example_dataloader'], denoiser = denoiser)
    
    return {
        "best_parameters": {
            "alpha": best_alpha,
            "scale1": best_scale1,
            "sigma1": best_sigma1,
            "scale2": best_scale2,
            "sigma2": best_sigma2
        },
        "test_metrics": results,
        "result_dir": str(save_dir_results),
    }

# Comparison with conventional methods
def run_comparison_conventional(args):
    # Building data block
    noise_param = args.sigma if args.noise_mode in ["Gaussian", "Rician"] else args.gain if args.noise_mode == "Poisson" else args.N0
    
    if args.operation == "Deblurring":
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.blur_type}" / args.method).resolve()
    elif args.operation == "Superresolution":
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.factor}" / args.method).resolve()
    elif args.operation == "CT":
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.num_angles}_Angles" / args.method).resolve()
    else:
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / args.method).resolve()

    data_dict = data.build_data_measurement(args, phase = "phase2", apply_A=False, save_dir=save_dir_data)

    print(f"Testing method {args.iteration_type} with {args.conv_prior_mode} Prior and {args.fidelity_mode} Fidelity for {args.operation} task with {args.noise_mode} of noise level {noise_param:.3f}")
    
    # Generate needed mathemaical terms for the conventional methods
    data_fidelity = build_data_fidelity(args)
    prior = build_prior(args)
    denoiser = build_denoiser(args)

    save_dir_results = (args.base_dir / "compare_runs" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / args.method / args.conv_prior_mode / args.iteration_type).resolve()
    save_dir_results = save_dir_results / getattr(args, "run_label", "default")

    if args.denoised_init:
        denoiser_init = _load_pure_denoiser_init(args)

        noise_lvl_range = np.arange(*args.noise_lvl_range)
        best_sigma = sub_find_best_sigma(args, denoiser_init, data_dict['physics_eval'], data_dict['val_dataloader'], noise_lvl_range)

        if args.operation == "Deblurring":
            save_dir_data_denoised = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.blur_type}" / args.method / "Denoised").resolve()
        elif args.operation == "Superresolution":
            save_dir_data_denoised = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.factor}" / args.method / "Denoised").resolve()
        elif args.operation == "CT":
            save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.num_angles}_Angles" / args.method).resolve()    
        else:
            save_dir_data_denoised = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / args.method / "Denoised").resolve()

        data_dict = data.build_data_measurement(args, phase = "phase2", apply_A=False, save_dir=save_dir_data_denoised, denoiser=denoiser_init, sigma = best_sigma)
    else:
        denoiser_init = None


    if args.conv_prior_mode == "pretrained":
        # For pretrained prior, we fine-tune the denoiser strength on the validation set
        noise_lvl_range = np.arange(*args.lambda_range)
        stepsize_range = np.arange(*args.stepsize_range)

        if args.fidelity_mode == "Poisson":
            ft = find_best_parameter_noise_BPnP(args, denoiser = denoiser, physics=data_dict['physics_eval'], dataloader=data_dict['val_dataloader'], max_iter=args.conv_max_iter_ft,
                              noise_lvl_range=noise_lvl_range, stepsize_range=stepsize_range, save_dir=None)
            result = best_model_eval_noise_BPnP(args, denoiser = denoiser, noise_lvl=ft['Best_noise'], physics=data_dict['physics_eval'], stepsize=ft['Best_stepsize'], max_iter=args.conv_max_iter,
                          dataloader=data_dict['test_dataloader'], example_dataloader=None, save_dir=None)
        
        else:
            ft = find_best_parameter_noise(args, iteration=args.iteration_type, data_fidelity=data_fidelity, prior=prior, physics=data_dict['physics_eval'], 
                                       dataloader=data_dict['val_dataloader'], noise_lvl_range=noise_lvl_range, stepsize_range=stepsize_range)

            result = best_model_eval_noise(args, iteration=args.iteration_type,data_fidelity=data_fidelity, prior=prior, noise_lvl=ft['Best_noise'], physics=data_dict['physics_eval'], 
                                       stepsize=ft['Best_stepsize'], dataloader=data_dict['test_dataloader'], example_dataloader=data_dict['example_dataloader'], save_dir=save_dir_results)
        
    else:
        # for fixed object prior, we fine-tune the regularization strength on the validation set
        lambda_range = np.arange(*args.lambda_range)
        stepsize_range = np.arange(*args.stepsize_range)
        ft = find_best_parameter_lambd(args, iteration=args.iteration_type, data_fidelity=data_fidelity, prior=prior, physics=data_dict['physics_eval'],
                                       dataloader=data_dict['val_dataloader'], lamb_reg_range=lambda_range, stepsize_range=stepsize_range, bkg = 8e-3)

        if args.fidelity_mode == "Poisson" and args.conv_prior_mode == "TV":    
            result = comparision_init_Poisson(args, alpha = ft['Best_lambda'], num_iter = args.conv_max_iter, num_subit=5, test_dataloader= data_dict['test_dataloader'],physics =data_dict['physics_eval'] ,
                            regularized=True,plot_results=False, example_dataloader=None, save_dir=save_dir_results, bkg = 8e-3) 
            
        else:
            result = best_model_eval_lamb(args, iteration=args.iteration_type,data_fidelity=data_fidelity, prior=prior, lambda_reg=ft['Best_lambda'], physics=data_dict['physics_eval'],
                                       stepsize=ft['Best_stepsize'], dataloader=data_dict['test_dataloader'], example_dataloader=data_dict['example_dataloader'], save_dir=save_dir_results)
    
    return {
        "best_parameters": ft,
        "test_metrics": result,
        "results_dir": str(save_dir_results)
    }

def run_comparison_IDBP(args):
    
    # ---- Building data block ----
    kernel = data.build_kernel(args)
    n_split = [args.n_train_images, args.n_val_images, args.n_test_images]
    noise_param = args.sigma if args.noise_mode in ["Gaussian", "Rician"] else args.gain if args.noise_mode == "Poisson" else args.N0
    
    if args.operation == "Deblurring":
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.blur_type}" / args.method).resolve()
    elif args.operation == "Superresolution":
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.factor}" / args.method).resolve()
    elif args.operation == "CT":
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.num_angles}_Angles" / args.method).resolve()    
    else:
        save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / args.method).resolve()
    
    data_dict = data.build_data_measurement(args, phase = "phase2", apply_A=False, save_dir=save_dir_data)

    denoiser = build_denoiser(args)

    if args.operation == "Deblurring":
        save_dir_results = (args.base_dir / "compare_runs" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.blur_type}" / args.method).resolve()
    elif args.operation == "Superresolution":
        save_dir_results = (args.base_dir / "compare_runs" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.factor}" / args.method).resolve()
    elif args.operation == "CT":
        save_dir_results = (args.base_dir / "compare_runs" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.num_angles}_Angles" / args.method).resolve()
    else:
        save_dir_results = (args.base_dir / "compare_runs" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / args.method).resolve()

    save_dir_results = save_dir_results / getattr(args, "run_label", "default")

    if args.operation == "Deblurring" and args.method == "IDBP":
        ft = find_best_epsilon(args, kernel=kernel, dataloader=data_dict['val_dataloader'], denoiser=denoiser, physics=data_dict['physics_eval'], delta = 1.)
        # ---- As suggested in the paper, we fixed delta and fine-tune only one parameter
        
        model_IDBP = Autotuned_IDBP(args, h = kernel,physics=data_dict['physics_eval'], denoiser = denoiser, delta = 1.0)

        result = model_IDBP.test(data_dict['test_dataloader'], save_dir=save_dir_results, sigma = ft['best_sigma'],
                                  num_it=args.idbp_max_iter, eps = ft['best_epsilon'], verbose = False, plot_results = False)
    
    else:
        ft = find_best_delta(args, data_dict['val_dataloader'], denoiser=denoiser, physics=data_dict['physics_eval'])
        model_IDBP = IDBP(args, physics=data_dict['physics_eval'], denoiser=denoiser)

        result = model_IDBP.test(data_dict['test_dataloader'], save_dir=save_dir_results, 
                                 sigma=ft['best_sigma'], max_iter=args.idbp_max_iter,
                                delta=ft['best_delta'], delta_step=args.idbp_delta_step, verbose = False, plot_results = False)

    return {
        "best_parameters": ft,
        "test_metrics": result,
        "results_dir": str(save_dir_results)
    }


def run_comparison_Rician(args):
    # ---- Building data block ----
    noise_param = args.sigma

    save_dir_data = (args.base_dir / "measurements" / args.operation / f"{args.noise_mode}_noise" / f"{noise_param:.2f}" / f"{args.num_angles}_Angles" / args.method).resolve()

    data_dict = data.build_data_measurement(args, phase = "phase2", apply_A=False, save_dir=save_dir_data)

    print(f"Testing method Rician Fidelity with TV Prior and {args.fidelity_mode} Fidelity for {args.operation} task with {args.noise_mode} of noise level {noise_param:.3f}")

    # ---- To avoid having to define to many parameters, simply reuse this! ----
    alpha_range = np.arange(*args.alpha_range)
    max_iter = args.rician_max_iter
    num_subit = args.rician_num_subit

    # ---- fine-tune ----
    best_params = find_best_param_rician(alpha_range, max_iter=args.rician_max_iter, num_subit=args.rician_num_subit, val_dataloader=data_dict['val_dataloader'], physics=data_dict['physics_eval'], device = args.device)
    # ---- Test ----
    results = best_alpha_eval(alpha=best_params['best_alpha'], max_iter=max_iter, num_subit=num_subit, test_dataloader=data_dict['test_dataloader'], physics=data_dict['physics_eval'], device = args.device)
    return results


# ---- FOR CODED DIFFRACTION ----
def build_data_CD(args, save_dir=None, denoiser_init=None, sigma=None, B =None):
    train_transform, test_transform = build_transforms(args)
    train_dataset, test_dataset, val_dataset = build_base_data(
        args,
        train_transform=train_transform,
        test_transform=test_transform,
    )
    noise_model = build_noise_model(args)

    if B is None:
        B = CDC(
            img_size=args.img_size_test,
            J=args.J,
            device=args.device,
            mask_type=args.mask_type,
        ).to(args.device)

    physics = dinv.physics.Physics(A=B, noise_model=noise_model)

    if save_dir is None:
        measurement_dir = (
            args.base_dir
            / "measurements"
            / args.dataset_name
            / args.operation
            / args.method
            / f"train{args.img_size}_test{args.img_size_test}_mask{args.mask_type}_gain{args.gain:.2f}_noise{args.noise_mode}"
        )
    else:
        measurement_dir = Path(save_dir).resolve()

    # Ensure the parent directory actually exists before making locks
    measurement_dir.mkdir(parents=True, exist_ok=True)

    eval_save_dir = measurement_dir / "Eval"
    eval_dataset_path = eval_save_dir / "dinv_dataset0.h5"
    
    # --- NEW: Robust Slurm Synchronization Markers ---
    done_file = measurement_dir / ".Eval_generation_done"
    lock_dir = measurement_dir / ".Eval.lock"

    got_lock = False
    
    while not done_file.exists():
        try:
            lock_dir.mkdir()
            got_lock = True
            break 
        except FileExistsError:
            time.sleep(5)

    if got_lock:
        try:
            if eval_save_dir.exists():
                shutil.rmtree(eval_save_dir)

            eval_dataset_path = dinv.datasets.generate_dataset(
                train_dataset=None,
                test_dataset=test_dataset,
                val_dataset=val_dataset,
                physics=physics,
                device=torch.device("cpu"),
                save_dir=eval_save_dir,
                val_datapoints=args.n_val_images,
                test_datapoints=args.n_test_images,
                num_workers=args.num_workers,
                overwrite_existing=True,
            )
            
            done_file.touch()
        finally:
            if lock_dir.exists():
                lock_dir.rmdir()

    if args.denoise_init and denoiser_init is not None and sigma is not None:
        test_dataset = DenoisedMeasurementDataset(dinv.datasets.HDF5Dataset(path=eval_dataset_path, split= "test", transform = None), denoiser_init, sigma, args.device)
        val_dataset = DenoisedMeasurementDataset(dinv.datasets.HDF5Dataset(path=eval_dataset_path, split = 'val', transform = None), denoiser_init, sigma, args.device)
    else:
        test_dataset = dinv.datasets.HDF5Dataset(path=str(eval_dataset_path), split="test")
        val_dataset = dinv.datasets.HDF5Dataset(path=str(eval_dataset_path), split="val")

        
    val_dataloader = DataLoader(val_dataset, batch_size=1, num_workers=args.num_workers, shuffle=False, pin_memory=True)
    test_dataloader = DataLoader(test_dataset, batch_size=1, num_workers=args.num_workers, shuffle=False, pin_memory=True)  

    return {
        "physics": physics,
        "B": B,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "dataset_path_eval": eval_dataset_path,
        "val_dataloader": val_dataloader,
        "test_dataloader": test_dataloader,
    }

def compare_MADMM(args):
    blocks = build_data_CD(args)

    # ---- Save the most important things out first ----
    B=blocks["B"]
    physics = blocks["physics"]
    val_dataset=blocks["val_dataset"]
    test_dataset=blocks["test_dataset"]

    # ---- Fine-tune the parameters ----
    scale_range = np.arange(*args.scale_MADMM_range)
    sigma_range = np.arange(*args.sigma_MADMM_range)
    
    # ---- This will be shared with the normal PnP ----
    num_it = args.num_it_ADMM
    num_subit = args.num_subit_ADMM
    num_init = args.num_init_ADMM

    n_channel = 1 # Since we denoise the measurements in each rep, it is fine to hard code it here
    our_model = bms.build_final_model(args, n_channel) 

    # ---- Load model more compactly :) ----
    our_model = _load_measurement_model(args, our_model)

    alpha_range = np.arange(*args.alpha_MADMM_range)
    regularized = True

    if not args.skip_tuning:
        best_params = ADMM_CD.tune_reg(args, alpha_range, num_it, num_subit, scale_range, sigma_range, val_dataset, physics, B=B,our_model=our_model,regularized=regularized)
    
    else:
        best_params = {'scale': args.scale_MADMM,
                        'sigma': args.sigma_MADMM,
                        'alpha': args.alpha_MADMM}
    save_dir_results = (args.base_dir / "compare_runs" / args.operation / f"{args.noise_mode}_noise" / f"{args.gain:.2f}" / "MADMM").resolve()
    result = ADMM_CD.test(args, dataset=test_dataset, numit=num_it, num_subit=num_subit,
                         num_init=num_init, scale=best_params["scale"], sigma1=best_params['sigma'], alpha=best_params['alpha'],
                         tol=5e-6, physics=physics, B=B, our_model=our_model, save_dir=save_dir_results, plot_results=False, regularized=regularized)

def compare_ADMM(args):
    blocks = build_data_CD(args)

    # ---- Save the most important things out first ----
    B=blocks["B"]
    physics = blocks["physics"]
    val_dataset=blocks["val_dataset"]
    test_dataset=blocks["test_dataset"]
    
    # ---- Note that different from MADMM, we have to build denoiser here ----
    denoiser = build_denoiser(args)

    # ---- Fine-tune the parameters ----
    scale_range = np.arange(*args.scale_ADMM_range)
    sigma_range = np.arange(*args.sigma_ADMM_range)
    
    # ---- This will be shared with the normal PnP ----
    num_it = args.num_it_ADMM
    num_subit = args.num_subit_ADMM
    num_init = args.num_init_ADMM

    regularized = True
    alpha_range = np.arange(*args.alpha_ADMM_range)

    if not args.skip_tuning:
        best_params = PnP_CD.tune_reg(args, alpha_range, num_it, num_subit, scale_range, sigma_range, val_dataset, B, tol=1e-6, denoiser=denoiser, regularized=regularized)
    else:
        best_params = {'scale': args.scale_ADMM,
                        'sigma': args.sigma_ADMM,
                        'alpha': args.alpha_ADMM}
    
    save_dir_results = (args.base_dir / "compare_runs" / args.operation / f"{args.noise_mode}_noise" / f"{args.gain:.2f}" / "PnP").resolve() 
    results = PnP_CD.test(args, test_dataset, num_it, num_subit, num_init, best_params['alpha'],
          best_params['scale'], best_params['sigma'], 1e-6, B, save_dir_results, plot_results=False, regularized=regularized,
          denoiser=denoiser)

def compare_AF(args):
    blocks = build_data_CD(args)

    # ---- Save the most important things out first ----
    B=blocks["B"]
    physics = blocks["physics"]
    val_dataset=blocks["val_dataset"]
    test_dataset=blocks["test_dataset"]
    
    # ---- This will be shared with the normal PnP ----
    num_it = args.num_it_AF
    num_init = args.num_init_AF

    regularized = args.regularized_AF

    if regularized:
        alpha_range = np.arange(*args.alpha_AF_range)
        best_params = tune_WF(args, val_dataset, B, num_it, num_init, tol=1e-6, alpha_range=alpha_range, verbose=False)
    
    
    if args.denoise_init:
        denoiser_init = _load_pure_denoiser_init(args)

        noise_lvl_range = np.arange(*args.noise_lvl_range)
        best_sigma = sub_find_best_sigma(args, denoiser_init, blocks['physics'], blocks['val_dataloader'], noise_lvl_range)
    
        denoised_data_path = (args.base_dir / "measurements" / args.dataset_name / args.operation / f"train{args.img_size}_test{args.img_size_test}_mask{args.mask_type}_gain{args.gain:.2f}_noise{args.noise_mode}" / "Eval" / f"denoised_sigma{best_sigma:.4f}.h5").resolve()
        # ---- Note: Reuse the SAME masks from the PRE-DENOISED process to remain consistent! ----
        blocks = build_data_CD(args, save_dir=denoised_data_path, denoiser_init=denoiser_init, sigma=best_sigma, B=B)
        val_dataset=blocks["val_dataset"]
        test_dataset=blocks["test_dataset"]

    save_dir_results = (args.base_dir / "compare_runs" / args.operation / f"{args.noise_mode}_noise" / f"{args.gain:.2f}" / "AF").resolve()
    results = test_WF(args, test_dataset, num_it, num_init, args.tol_AF, B, save_dir_results, verbose =False, regularized=regularized, alpha=best_params['alpha'])



def compute_SNR(args):
    blocks = build_data_CD(args)
    snr = dinv.metric.SNR()

    # Save the most important things out first
    B=blocks["B"]
    physics = blocks["physics"]
    val_dataset=blocks["val_dataset"]
    test_dataset=blocks["test_dataset"]

    SNRs = torch.zeros(len(test_dataset))
    for k, (x, y) in enumerate(test_dataset):
        x,y = x.to(args.device), y.to(args.device)

        Ax = physics.A(x).to(args.device)
        snr_b = snr(y, Ax).item()
        SNRs[k] = snr_b

    SNR_mean = SNRs.mean().item()
    SNR_std = SNRs.std(unbiased = len(SNRs)> 1).item()

    print(f"SNR for {args.gain:.1f} is {SNR_mean:.3f} +- {SNR_std:.3f} dB")

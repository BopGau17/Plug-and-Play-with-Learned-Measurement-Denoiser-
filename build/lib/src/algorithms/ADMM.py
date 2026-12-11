from torch.utils._pytree import tree_map
import torch
import numpy as np
import deepinv as dinv
import time

from src.algorithms.MPnP import AGD, ADMM_CD, add_nested, sub_nested
from src.algorithms.AmplitudeFlow import spectral_init
from src.utils.metrics import PSNR_P


def compute_lipschitz(y, bkg, spec_norm):
  y_max = torch.max(y)
  factor = y_max / bkg**2
  return spec_norm * factor

p_loss = dinv.metric.PSNR()
p_loss_phase = PSNR_P()
s_loss = dinv.metric.SNR()


m_loss = dinv.metric.SSIM()
TV_prior = dinv.optim.TVPrior()
W_prior = dinv.models.WaveletDenoiser(wv='haar')
T_prior = dinv.optim.Tikhonov()


# Note that for ADMM, if the first step has multiple solution, then ADMM can diverge, see Lecture Note ML for IP or Convex Analysis
def Poisson_ADMM(args, x0, y, num_iter, num_subit, physics, bkg = 1e-8, sigma=None,
         p2 = None, early_stop =True, verbose = False,xt = None, tol=5e-6,
         prior_mode=None, alpha=None ,regularized = False, denoiser = None):
    r"""
      This function is almost identical to that of MPnP, but it is intended for Poisson fidelity with tunable background parameter to 
      guarantee Lipschitz continuity of the gradient of the fidelity term. The main difference is that we use the gradient descent to solve the sub-optimization problem for the x-update, and we use the proximal operator to solve the z-update.
      The b-update is also different from that of MPnP, as it is a simple update of the dual variable.
    """

    if x0.ndim == 2:
        x0 = x0.unsqueeze(0).unsqueeze(0)
    if x0.ndim == 3:
        x0 = x0.unsqueeze(0)
    if xt.ndim == 3:
        xt_b = xt.unsqueeze(0)

    if regularized and args.prior_mode == "pretrained":
        denoiser.eval()

    active_prior = prior_mode if prior_mode is not None else getattr(args, "conv_prior_mode", None)
    if regularized:
        if active_prior == "TV":
            z2 = TV_prior.nabla(x0)
        elif active_prior == "Tikhonov" or args.prior_mode == "pretrained":
            z2 = x0
        elif active_prior == "pretrained":
            raise NotImplementedError(
                "Poisson_ADMM does NOT implemented prior_mode == 'pretrained', please refer to BPnP instead."
            )

    # ---- Initialization for b ----::
    if regularized and args.conv_prior_mode is not None:
        b2 = tree_map(lambda t: torch.zeros_like(t) if torch.is_tensor(t) else t, z2)
    
    if args.operation == "PhaseRetrieval":
        raise NotImplementedError("Poisson_ADMM does NOT implement PhaseRetrieval.")

    if args.operation == "Deblurring":
        spec = 1.0 
    else:
        spec = physics.compute_norm(torch.rand_like(x0), max_iter = 10000,verbose = False, squared = True).item()

    # ---- Compute all the necessary stepsize ----
    Lip = compute_lipschitz(y, bkg, spec)
    gamma = Lip*1.05

    if xt is not None:
      xt_b = xt.unsqueeze(0)

    constr_er = torch.zeros(num_iter + 1)
    with torch.no_grad():
        x = x0
        if xt is not None:
            error = torch.zeros((num_iter + 1))
            error[0] = torch.linalg.vector_norm(x-xt_b) / torch.linalg.vector_norm(xt_b)

        for ik in range(num_iter):
        # ---- update x ----
            x_old = x
            if args.operation == "PhaseRetrieval":
                x = x ##TODO
            else:
                if regularized:
                    if args.conv_prior_mode == 'TV':
                        grad = lambda x: physics.A_adjoint(-y / (physics.A(x) + bkg)  + 1) + gamma*TV_prior.nabla_adjoint(TV_prior.nabla(x)-z2+b2)
                        nu = 1.0 /(1.1*(Lip + 8*gamma)) # recall the spectral norm of the discrete difference in 2D
                    elif args.conv_prior_mode == 'Tikhonov' or args.conv_prior_mode == 'pretrained':
                        grad = lambda x: physics.A_adjoint(-y / (physics.A(x) + bkg)  + 1)  + gamma*(x - z2 + b2)
                        nu = 1.0 /(1.1*(Lip + 1*gamma)) # obviously 1
                else: # No Regularization
                    grad = lambda x: physics.A_adjoint(-y / (physics.A(x) + bkg)  + 1)
                    nu = 1.0 / (1.1*Lip)


            x = AGD(x, nu, grad, num_subit, it_thr=1e-5)

        # ---- update z ----
            if args.conv_prior_mode == "TV":
              z2_input = TV_prior.nabla(x) + b2
              z2 = TV_prior.prox(z2_input, gamma = alpha/gamma)
            elif args.conv_prior_mode == "Tikhonov":
              z2_input = x + b2
              z2 = T_prior.prox(z2_input, gamma = alpha/gamma)


        # ---- update b ----
            if args.conv_prior_mode == "TV":
                b2 = b2 + TV_prior.nabla(x) - z2
            elif args.conv_prior_mode == "Tikhonov" or args.conv_prior_mode=="pretrained":
                b2 = b2 + (x - z2)

            if xt is not None:
                error[ik + 1] = p_loss(x, xt).item()

        # ---- Verbose chunk ----
            if verbose:
                if xt_b is not None:
                  if ik % 10 == 0:
                    print(f"Iteration: {ik} | Rel. error: {torch.linalg.vector_norm(x - x_old) / (torch.linalg.vector_norm(x_old)+1e-6):.3e} | PNSR: {error[ik+1]:.5f} | SSIM: {m_loss(x, xt).item():.5f}")
                    if ik % 50 == 0:
                      dinv.utils.plot([x, xt], ["Reconstruction", "Groundtruth"], figsize=(7,7))

            if early_stop:
                if torch.linalg.vector_norm(x - x_old) / (torch.linalg.vector_norm(x_old)+1e-6) < tol:
                    print(f"Early stopped at iteration {ik}")
                    break
            torch.cuda.empty_cache()

    # ----Compute the PSNR comparing to the groundtruth and output it as well ----
    if xt is not None:
        final_PSNR = p_loss(x, xt).item()
        return x, error
    else:
        return x

def tune_reg_CD(args, alpha_range, num_it, num_subit, scale_range, sigma_range, val_dataset, physics,B, our_model, regularized=False):
  # Tune with best SNR
  best_PSNR = -99
  best_time = -999

  best_alpha = -10
  best_scale = -1
  best_sigma = -1

  for alpha in alpha_range:
    for sigma in sigma_range:
      for scale in scale_range:
        PSNR_b = []
        time_b = []
        print(f"Testing alpha {alpha:.2f} and scale {scale:.2f} and sigma {sigma:.2f}")
        for item in val_dataset:

          xb, yb = item[0], item[1]
          xb = xb.unsqueeze(0).to(args.device)
          #print(xb.size())
          yb = yb.unsqueeze(0).to(args.device)
          #print(yb.size())

          x0b = spectral_init(args, yb, B, num_iter = 200)
          #print(x0b.size())

          t_start = time.perf_counter()
          rec_b, constr_er, rel_error, error = ADMM_CD(args, x0=x0b, y_m=yb, num_iter=num_it, our_model=our_model,
                                                                num_subit=num_subit, mode = 'TV', scale = scale, physics = physics, sigma1 = sigma, B=B,
                                                    verbose = False,xt = xb, regularized = regularized, alpha = alpha, early_stop=True, tol = 1e-6)
          t_end = time.perf_counter()
          time_b.append(t_end - t_start)
          PSNR_b.append(p_loss(rec_b.abs(), xb.abs()).item())

        PSNR_b = torch.tensor(PSNR_b)
        time_b = torch.tensor(time_b)
        mean_PSNR = PSNR_b.mean()
        mean_time = time_b.mean()
        std_PSNR = PSNR_b.std()
        print(f"alpha: {alpha:.2f}, scale {scale:.2f} and sigma {sigma:.2f} has PSNR: {mean_PSNR:.3f} +- {std_PSNR:.3f}")

        if mean_PSNR > best_PSNR:
          best_PSNR = mean_PSNR
          best_alpha = alpha
          best_scale = scale
          best_sigma = sigma
          best_time = mean_time

  print(f"best alpha: {best_alpha:.2f}, best scale {best_scale:.2f} and best sigma {best_sigma:.2f} with best time: {best_time:.2f} ")
  return {"alpha": best_alpha,
          "scale": best_scale,
          "sigma": best_sigma,
          "time": best_time}

def test_CD(args, dataset, numit, num_subit, num_init, scale, sigma1, alpha, tol, physics, B, our_model, save_dir, plot_results=False, regularized=False):
  PSNRs = []
  SNRs = []
  PSNRs_p = []
  total = len(dataset)

  # Diagnostics
  constr_errors = torch.zeros(len(dataset), numit+1)
  rel_errors = torch.zeros(len(dataset), numit+1)

  if save_dir is not None:
      save_dir.mkdir(parents=True, exist_ok=True)

  for i, item in enumerate(dataset):
    x_b, y_b = item[0], item[1]
    x_b = x_b.unsqueeze(0).to(args.device)
    y_b = y_b.unsqueeze(0).to(args.device)

    # First run initialization
    x0_b = spectral_init(args, y=y_b, B=B, num_iter=num_init)

    # Progress bar
    filled = int(40 * i / total)
    bar = "█" * filled + "░" * (40 - filled)
    print(f"\r[{bar}] {i}/{total}", end="", flush=True)

    # The actual iteration
    rec, constr_er, rel_error, error = ADMM_CD(args, x0=x0_b, sigma1=sigma1, y_m=y_b, num_iter=numit, num_subit=num_subit,
                                              physics=physics, our_model=our_model, B=B, # keep for initialization / measurement-side utilities
                                              mode='TV', gamma=1.0, verbose=True, xt=x_b, alpha=alpha, tol=tol,
                                              regularized=regularized, scale=scale, early_stop=True)

    rec_corrected = p_loss_phase._align_global_phase(rec, x_b)

    psnr_batch = p_loss(rec.abs(), x_b.abs()).item()
    snr_batch = s_loss(rec_corrected.abs(), x_b.abs()).item()
    psnr_phase_batch = p_loss_phase(rec, x_b).item()
    
    constr_errors[i,:] = torch.as_tensor(constr_er, dtype=constr_errors.dtype)
    rel_errors[i,:] = torch.as_tensor(rel_error, dtype=rel_errors.dtype)

    #if i == (len(dataset) - 1):
    if plot_results:
        dinv.utils.plot([x_b, x0_b, rec],
                ['Groundtruth','Initialization','Reconstruction'],
                subtitles = ["SSIM & PSNR:"] + [f"{s_loss(x0_b.unsqueeze(0), x_b.unsqueeze(0)).item():.3f} & {p_loss(x0_b.abs().unsqueeze(0), x_b.abs().unsqueeze(0)).item():.3f} dB "] + [f"{s_loss(rec.unsqueeze(0), x_b.unsqueeze(0)).item():.3f} & {p_loss(rec.abs().unsqueeze(0), x_b.abs().unsqueeze(0)).item():.3f} dB"],
                figsize= (8,8))

    PSNRs.append(psnr_batch)
    SNRs.append(snr_batch)
    PSNRs_p.append(psnr_phase_batch)

    if save_dir is not None:
      torch.save(rec, save_dir  / f"recon_{i:03d}.pt")
    
  if save_dir is not None:  
    torch.save(rel_errors, save_dir/"rel_errors.pt")
    torch.save(constr_errors, save_dir/"constr_errors.pt")


  PSNRs = torch.tensor(PSNRs)
  SNRs = torch.tensor(SNRs)
  PSNRs_p = torch.tensor(PSNRs_p)

  # Calculate the mean and std of each metric(s)
  mean_PSNR = PSNRs.mean()
  std_PSNR = PSNRs.std()
  mean_PSNR_p = PSNRs_p.mean()
  std_PSNR_p = PSNRs_p.std()
  mean_SNR = SNRs.mean()
  std_SNR = SNRs.std()

  print(f"PSNR_a: {mean_PSNR:.3f} +- {std_PSNR:.3f} dB | PSNR_p: {mean_PSNR_p:.3f} +- {std_PSNR_p:.3f} dB  | SNR {mean_SNR:.3f} +- {std_SNR:.3f}")
  return {"PSNRs": PSNRs,
          "PSNRs_p": PSNRs_p,
          "SNRs": SNRs,
          "Constraints": constr_errors,
          "Relative error": rel_errors}

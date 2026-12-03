from torch.utils._pytree import tree_map
import torch
import numpy as np
import deepinv as dinv

from algo.AGD import AGD
from utils.operation_nested import add_nested, sub_nested
from utils.compute_spectral_norm import compute_spectral_norm


def compute_lipschitz(y, bkg, spec_norm):
  y_max = torch.max(y)
  factor = y_max / bkg**2
  return spec_norm * factor

p_loss = dinv.metric.PSNR()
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
    if x0.ndim == 3:
        x0 = x0.unsqueeze(0)
    if xt.ndim == 3:
        xt_b = xt.unsqueeze(0)

    if regularized and args.prior_mode == "pretrained":
        denoiser.eval()

    if regularized:
        if args.conv_prior_mode == "TV":
            z2 = TV_prior.nabla(x0)
        elif args.prior_mode == "Tikhonov" or args.prior_mode == "pretrained":
            z2 = x0

    # ---- Initialization for b ----::
    if regularized and args.conv_prior_mode is not None:
        b2 = tree_map(lambda t: torch.zeros_like(t) if torch.is_tensor(t) else t, z2)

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
import deepinv as dinv
import torch 

def B_PnP(x0, y, sigma, physics, denoiser, bkg = 1e-4, alpha = 0.95, 
            lamb = 1.5, num_iter = 500, tol = 1e-5, verbose = False, xt = None):
  r"""
    This function implements the Bregman Plug-and-Play functions originated from the paper "Convergent Bregman Plug-and-Play Image Restoration for Poisson Inverse Problems": https://arxiv.org/abs/2306.03466 
  """
  grad_f = lambda x: physics.A_adjoint(1.0 - y / (physics.A(x) + bkg))
  x = torch.clamp(x0, min=1e-6)

  if xt.ndim == 3:
    xt = xt.unsqueeze(0)
  with torch.no_grad():
    for ik in range(num_iter):
      x_old = x

      # ---- Iteration ----
      grad_step = x / (1 + lamb * x * grad_f(x))
      x = torch.clamp(denoiser(grad_step, sigma = sigma),min = 1e-6)
      
      # ---- Additional Relaxation Step, which can be turned off by setting alpha = 1.0 ----
      x = (1-alpha)*x_old + alpha*x

      # ---- Early stopping chunk ----
      rel_change = torch.linalg.norm(x - x_old) / (torch.linalg.norm(x_old) + 1e-6)
      if rel_change < tol:
        break

      # ---- Verbose chunk ----
      if verbose:
          if xt is not None:
           if ik % 10 == 0:
              print(f"Iteration: {ik} | Rel. error: {rel_change:.3e} | PNSR: {p_loss(x, xt).item():.5f} | SSIM: {m_loss(x, xt).item():.5f}")
              if ik % 50 == 0:
                 dinv.utils.plot([x, xt], ["Reconstruction", "Groundtruth"], figsize=(7,7))
          else:
              print(f"Iteration: {ik} | Const. error: {constr_er[ik+1]:.3e}")
  return x

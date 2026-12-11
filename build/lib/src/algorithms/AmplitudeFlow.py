import torch
import deepinv as dinv
import numpy as np
import time
from src.utils.metrics import PSNR_P

#, complex_sign, spectral_init, grad_descent_new, complex_tv_prox

TV = dinv.optim.TVPrior(n_it_max = 100)
p_loss_phase = PSNR_P()
p_loss = dinv.metric.PSNR(max_pixel=None)
m_loss = dinv.metric.SSIM()
s_loss = dinv.metric.SNR()


def spectral_init(args, y, B, num_iter = 100):
  spec_norm = np.sqrt(4*args.img_size_test**2)
  y_int = y**2
  lamb = args.img_size_test * (y.sum() / spec_norm)
  m = y.shape[-1]*y.shape[-2]*y.shape[1]

  # Initialize vector for Power iteration
  z0 = torch.rand_like(B.adjoint(y), dtype=torch.complex64)
  z0 = z0 / torch.linalg.norm(z0)
  z0 = z0.to(args.device)

  for _ in range(num_iter):
    Az = y* (B.linear_forward(z0))
    z0 = B.adjoint(Az)
    z0 = z0 / torch.linalg.norm(z0) * 1/m

  # since deepinv gives back intensity instead of amplitude, we need to squared it back, this is the first step in the Alg.1 of the original paper
  init = z0 * torch.sqrt(lamb)
  return init

def complex_sign(z, eps = 1e-12):
    absz = torch.abs(z)
    return torch.where(absz > eps, z / absz, torch.zeros_like(z))


def grad_descent_new(x0, y, grad, num_subit, a=1.0, eps=1e-5, verbose=False):
    r"""
      Non-accelerated version of Gradient descent, compatible with Amplitude Flow
    """
    x = x0.clone()
    lr = 1/a

    for ik in range(num_subit):
      x_old = x
      x = x - lr * grad(x)
      if torch.linalg.norm(x - x_old)/(torch.linalg.norm(x_old) + 1e-6) < eps:
        break
      if verbose:
        print(f"Gradient norm: {torch.linalg.norm(grad(x)):.3f} and Rel. Error: {torch.linalg.norm(x - x_old)/(torch.linalg.norm(x_old) + 1e-6):.3e}")
    return x

def complex_TV_prox(x, gamma):
  r"""
    return proximal mapping of TV in case of complex-valued tensor
    This simply corresponds to taking simples proximal mapping version of the L_1 norm for complex numbers, i.e. for the parametrization \|\nabla f\|_1
  """
  sgn = complex_sign(x)
  mag = torch.abs(x)
  y = torch.maximum(mag-gamma, torch.zeros_like(mag))

  return y * sgn
def complex_tv_prox(f, gamma, num_iter=200, tol=1e-5):
    """
    Proximal operator of anisotropic complex-valued L1-TV.
    This version corresponds instead to the "direct" parametrization TV(f) instead. To be more precise, this function instead approximates the solution of the proximal problem
    
    argmin_u 0.5 * \|u-f\|^2 + gamma * TV(u)
    
    """
    if gamma < 0:
        raise ValueError("gamma must be nonnegative")

    if gamma == 0:
        return f.clone()

    # ---- Hand-implemented the nabla (finite-difference) operator ----
    def gradient(u):
        dx = torch.zeros_like(u)
        dy = torch.zeros_like(u)

        dx[..., :-1] = u[..., 1:] - u[..., :-1]
        dy[..., :-1, :] = u[..., 1:, :] - u[..., :-1, :]

        return dx, dy

    # ---- Adjoint of the nabla (finite-difference) operator ----
    def adjoint(px, py):
        dx_adj = torch.cat(
            [torch.zeros_like(px[..., :1]), px[..., :-1]],
            dim=-1
        ) - px

        dy_adj = torch.cat(
            [torch.zeros_like(py[..., :1, :]), py[..., :-1, :]],
            dim=-2
        ) - py

        return dx_adj + dy_adj

    # ||K||^2 <= 8 for the 2D forward-difference operator, this is a well-known result.
    tau = 0.3
    sigma = 0.3
    theta = 1.0

    u = f.clone()
    u_bar = u.clone()

    px = torch.zeros_like(f)
    py = torch.zeros_like(f)

    for _ in range(num_iter):
        u_old = u

        # ---- Dual update ----
        gx, gy = gradient(u_bar)

        px = px + sigma * gx
        py = py + sigma * gy

        px = px / torch.clamp(
            torch.abs(px) / gamma, min=1.0
        )
        py = py / torch.clamp(
            torch.abs(py) / gamma, min=1.0
        )

        # ---- Primal update: prox of 0.5 * ||u - f||^2 ----
        u = (u - tau * adjoint(px, py) + tau * f) / (1 + tau)

        # ---- Extrapolation step (~acceleration)  ----
        u_bar = u + theta * (u - u_old)

        # ---- Optional stopping criterion ----
        rel_err = (
            torch.linalg.vector_norm(u - u_old)
            / (torch.linalg.vector_norm(u_old) + 1e-8)
        )

        if rel_err.item() < tol:
            break

    return u

def FBS_new(x0, y, grad, num_subit, a=1.0, eps=1e-5, verbose=False, regularized=False, prox=None):
    r"""
      This is a version of Amplitude Flow with regularization.
      This simply corresponds to Proximal Gradient Descent. 
    """
    x = x0.clone()
    lr = 1/a
    
    rel_error = torch.zeros(num_subit+1)
    rel_error[0] = 1.0

    for ik in range(num_subit):
      x_old = x
      x = x - lr * grad(x)
      if regularized:
        x = prox(x)
      
      rel_change = torch.linalg.norm(x - x_old)/(torch.linalg.norm(x_old) + 1e-6)
      rel_error[ik+1] = rel_change.item()

      if rel_change < eps:
        break
      if verbose:
        print(f"Gradient norm: {torch.linalg.norm(grad(x)):.3f} and Rel. Error: {torch.linalg.norm(x - x_old)/(torch.linalg.norm(x_old) + 1e-6):.3e}")
    return x, rel_error

def tune_WF(args, dataset, B, numit, num_init, tol, alpha_range, verbose=False):
  best_PSNR = -99
  best_time = -999
  best_alpha = -10
  regularized = args.regularized_AF
  spec_norm = np.sqrt(4*args.img_size_test**2)
  
  for alpha in alpha_range:
    PSNR_b = []
    time_b = []
    for item in dataset:
      xb, yb = item[0], item[1]
      xb = xb.unsqueeze(0).to(args.device)
      yb = yb.unsqueeze(0).to(args.device)

      x0b = spectral_init(args, yb, B, num_iter = num_init)

      t_start = time.perf_counter()
      grad = lambda x: B.adjoint(B.linear_forward(x) - yb * complex_sign(B.linear_forward(x)))
      prox = lambda x: complex_tv_prox(x, gamma = alpha)
      rec_b, rel_error = FBS_new(x0b, yb, grad, numit, a=spec_norm**2, eps=tol, verbose=verbose, regularized=True, prox=prox)
      t_end = time.perf_counter()
      time_b.append(t_end - t_start)
      PSNR_b.append(p_loss(rec_b.abs().unsqueeze(0), xb.abs().unsqueeze(0)).item())
    
    PSNR_b = torch.tensor(PSNR_b)
    time_b = torch.tensor(time_b)
    mean_PSNR = PSNR_b.mean()
    mean_time = time_b.mean()
    std_PSNR = PSNR_b.std()
    print(f"alpha: {alpha:.0e} has PSNR: {mean_PSNR:.3f} +- {std_PSNR:.3f}")  

    if mean_PSNR > best_PSNR:
      best_PSNR = mean_PSNR
      best_alpha = alpha
      best_time = mean_time
      print(f"best alpha: {best_alpha:.2f} with best time: {best_time:.2f} ")
    
  return {"alpha": best_alpha,
          "time": best_time}
      

def test_WF(args, dataset, numit, num_init, tol, B, save_dir, verbose =False, regularized=False, alpha=None):
  PSNRs = []
  SNRs = []
  PSNRs_p = []
  total = len(dataset)
  spec_norm = np.sqrt(4*args.img_size_test**2)
  rel_errors = torch.zeros(total, numit+1)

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
    if regularized:
      prox  = lambda x: complex_tv_prox(x, gamma = alpha)
    else:
      prox = None

    grad = lambda x: B.adjoint(B.linear_forward(x) - y_b * complex_sign(B.linear_forward(x)))
    rec, rel_error = FBS_new(x0=x0_b, y=y_b, grad=grad, num_subit=numit, verbose = False, a = spec_norm**2, eps = tol, prox=prox, regularized=regularized)

    rec_corrected = p_loss_phase._align_global_phase(rec, x_b)

    psnr_batch = p_loss(rec.abs().unsqueeze(0), x_b.abs().unsqueeze(0)).item()
    snr_batch = s_loss(rec_corrected.unsqueeze(0).abs(), x_b.unsqueeze(0).abs()).item()
    psnr_phase_batch = p_loss_phase(rec_corrected.unsqueeze(0), x_b.unsqueeze(0)).item()
    rel_errors[i,:] = rel_error

    if i == (len(dataset) - 1) and verbose:
      dinv.utils.plot([x_b, x0_b, rec],
                ['Groundtruth','Initialization','Reconstruction'],
                subtitles = ["SNR & PSNR:"] + [f"{s_loss(x0_b.unsqueeze(0), x_b.unsqueeze(0)).item():.3f} & {p_loss(x0_b.abs().unsqueeze(0), x_b.abs().unsqueeze(0)).item():.3f} dB "] + [f"{s_loss(rec_corrected.unsqueeze(0), x_b.unsqueeze(0)).item():.3f} & {p_loss(rec_corrected.abs().unsqueeze(0), x_b.abs().unsqueeze(0)).item():.3f} dB"],
                figsize= (8,8))

    PSNRs.append(psnr_batch)
    SNRs.append(snr_batch)
    PSNRs_p.append(psnr_phase_batch)

    if save_dir is not None:
      torch.save(rec, save_dir  / f"recon_{i:03d}.pt")
      torch.save(rel_errors, save_dir / "errors.pt")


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
          "Relative error": rel_errors}

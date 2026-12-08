from src.utils.metrics import PSNR_P
from src.algorithms.AmplitudeFlow import grad_descent_new, complex_TV_prox, complex_sign

from torch.utils._pytree import tree_map
import torch
import numpy as np
import deepinv as dinv

p_loss = dinv.metric.PSNR()
p_loss_phase = PSNR_P()
m_loss = dinv.metric.SSIM()
TV_prior = dinv.optim.TVPrior()
W_prior = dinv.models.WaveletDenoiser(wv='haar')
T_prior = dinv.optim.Tikhonov()

# ---- Helper for the Wavelet regularizer ----
def add_nested(a, b):
    if isinstance(a, list):
        return [add_nested(x, y) for x, y in zip(a, b)]
    if isinstance(a, tuple):
        return type(a)(add_nested(x, y) for x, y in zip(a, b))
    return a + b

def sub_nested(a, b):
    if isinstance(a, list):
        return [sub_nested(x, y) for x, y in zip(a, b)]
    if isinstance(a, tuple):
        return type(a)(sub_nested(x, y) for x, y in zip(a, b))
    return a - b


@torch.no_grad()
def AGD(x0, nu, grad, num_iter, it_thr = 0):
    r"""
    Perform accelerated Gradient descent with given gradient and stepsize nu
    """
    x = x0.clone()
    z = x0.clone()

    for k in range(num_iter):
        x_old = x
        theta = 2.0/(2.0 + k)

        # AGD iteration
        u = (1 - theta)*x + theta*z
        g = grad(u)
        x = u - nu*g
        z = x_old + (x - x_old)*1/theta

        if it_thr > 0 and torch.linalg.vector_norm(g) < it_thr:
            break
        
    return x

def ADMM(args,x0, y_m, num_iter, num_subit, physics, model = None, scale = 1e-4, sigma1= 0.025, sigma2 = None,
         scale2 = None, gamma = 1.0, early_stop =True, verbose = False,xt = None,
         prior_mode=None, alpha=None ,regularized = False, denoiser = None):
    r"""
    This function perform the PnP-algorithm with the implicitly defined data-fidelity term
    For prior_mode, one can currently choose between "Tikhonov", "TV" or "Wavelet" (this implementation is "safer"). 
    Otherwise, one can give in a pretrained Denoiser. Note that the Denoiser should be "non-blind".
    """
    
    if model is None:
        raise ValueError("Measurement-Denoiser model needed for PnP-ADMM!")

    if x0.ndim == 3:
        x0 = x0.unsqueeze(0)

    if regularized and prior_mode == "pretrained":
        denoiser.eval()

    # ---- Initialization for z's ----
    z = y_m.clone()
    if args.operation in ['Deblurring', 'Superresolution', 'Inpainting']:
        z = torch.clamp(z, min=0.0, max = 1.0)

    if regularized:
        if prior_mode == "TV":
            z2 = x0 
        elif prior_mode == "Wavelet":
            z2 = W_prior.dwt(x0)
        elif prior_mode == "Tikhonov" or prior_mode == "pretrained":
            z2 = x0

    # ---- Initialization for b's ----
    b = torch.zeros_like(z)
    if regularized:
        b2 = tree_map(lambda t: torch.zeros_like(t) if torch.is_tensor(t) else t, z2)

    if args.operation == "Deblurring":
        spec = 1.
    elif args.operation == "PhaseRetrieval":
        spec = None 
    else:    
        spec = physics.compute_norm(torch.rand_like(x0), max_iter = 10000,verbose = False, squared = True).item()

    if xt is not None:
      xt_b = xt.unsqueeze(0)

    constr_er = torch.zeros(num_iter + 1)
    with torch.no_grad():
        x = x0
        constr_er[0] = torch.linalg.vector_norm(physics.A(x0) - z, dim = tuple(range(1, x.dim())), ord = 2)**2
        bs = torch.zeros(num_iter)
        
        if xt is not None:
            error = torch.zeros((num_iter + 1))
            error[0] = torch.linalg.vector_norm(x-xt_b) / torch.linalg.vector_norm(xt_b)
        
        error_meas = torch.zeros(num_iter + 1)
        error_meas[0] = torch.linalg.vector_norm(z-y_m) / torch.linalg.vector_norm(y_m)
        
        # ---- Configuration for the denoiser(s) ----
        # NOTE: it is possible to consider a noise level scheduler here.
        p = scale
        current_sigma = sigma1
        current_sigma2 = sigma2


        if regularized and prior_mode != "pretrained":
            if alpha is None:
                raise ValueError("Regularization strength needed!")
            else:
                alpha_reg = alpha
        elif regularized and prior_mode == "pretrained":
            alpha_reg = 0
        
        for ik in range(num_iter):
        
        # ---- update z's ----
            z_input = physics.A(x) - b
            z = model(z_input, y_m = y_m, sigma = current_sigma).clamp(0,1)
            p=scale 
            z = p*z + (1-p)*z_input

            if regularized:
                if prior_mode == "TV":
                    z2 = TV_prior.prox(x-b2, gamma=alpha_reg)
                elif prior_mode == "Wavelet":
                    coeffs = sub_nested(b2, W_prior.dwt(x))
                    z2 = W_prior.threshold_ND(coeffs, ths=alpha_reg)
                elif prior_mode == "Tikhonov":
                    z2 = T_prior.prox(x-b2, gamma=alpha_reg)
                elif prior_mode == "pretrained" and scale2 is not None:
                    z2_input = x - b2
                    z2 = denoiser(z2_input, sigma = current_sigma2) 
                    z2 = scale2*z2 + (1-scale2)*z2_input

            
            constr_er[ik+1] = torch.linalg.vector_norm(physics.A(x) - z, dim = tuple(range(1, x.dim())), ord = 2)**2
        # ---- update b's ----
            b = b - physics.A(x) + z
            if prior_mode == "TV":

                b2 = b2 - x + z2
            elif prior_mode == "Wavelet":
                b2 = add_nested(b2, sub_nested(b2, W_prior.dwt(x)))
            elif prior_mode == "Tikhonov" or prior_mode=="pretrained":
                b2 = b2 - x + z2

        # ---- update x ----
            x_old = x
            if regularized:
                  if prior_mode == 'TV':
                        grad = lambda x: physics.A_adjoint(physics.A(x) - z - b) + x - z2 -b2
                        nu = 1.0 /(1.1*(gamma*spec + 1)) 
                  elif prior_mode == 'Wavelet':    
                        grad = lambda x: physics.A_adjoint(physics.A(x) - z - b) + W_prior.iwt(sub_nested(sub_nested(W_prior.dwt(x), z2),b2)) 
                        nu = 1.0 /(1.1*(gamma*spec + 2)) 
                  elif prior_mode == 'Tikhonov' or prior_mode == 'pretrained':
                        grad = lambda x: physics.A_adjoint(physics.A(x) - z - b) + (x - z2 - b2)
                        nu = 1.0 /(1.1*(gamma*spec + 1)) 
            else:
                  grad = lambda x: physics.A_adjoint(physics.A(x) - z - b) 
                  nu = 1.0 / (1.1*gamma*spec)
            x = AGD(x, nu, grad, num_subit)
            x = x.clamp(min=0.0, max=1.0)
            
            if xt is not None:
                error[ik + 1] = p_loss(x, xt)

        # ---- Early-stopping chunk: via relative change of iterates ----
            if early_stop:
                if ik > 0 and torch.linalg.vector_norm(x - x_old) / (torch.linalg.vector_norm(x_old)+1e-8) < args.tol:
                    print(f"Early stopped at iteration {ik}")
                    break
                
        # ---- Verbose chunk ----
            if verbose:
                if xt_b is not None:
                    print(f"Iteration: {ik} Const. error: {constr_er[ik+1]:.1f} PNSR: {error[ik+1]:.5f}")
                    dinv.utils.plot([x, z, xt_b], ["Reconstruction", "Constraint variable", "Groundtruth"])
                else:
                    print(f"Iteration: {ik} Const. error: {constr_er[ik+1]:.1f}")
    
    if xt is not None:
        final_PSNR = p_loss(x, xt)
        return x, constr_er, error, final_PSNR
    else:
        return x, constr_er


# NOTE: For Coded Diffraction, due to different data generation (complex-valued with amplitude ans phase generation), a different iteration with denoiser applied separately to each representation is provided
def ADMM_CD(args, x0, sigma1, y_m, num_iter, num_subit, physics, our_model, B,
         mode='TV', gamma=1.0, verbose=False, xt=None, alpha=None, tol=5e-6,
         regularized=False, scale=None, early_stop=False):
    r""" 
        This ADMM iteration can only be used for Coded diffraction
    """

    spec_norm = np.sqrt(4*args.img_size_test**2)
    eps = 1e-12 
           
    # --- Batch-dimension added if required ---
    if x0.dim() == 2:
      x0 = x0.unsqueeze(0)

    y_amp = y_m.clone()

    # --- amplitude-space variable: z ≈ |B x| ---
    z = y_amp.clone()
    b = torch.zeros_like(z)

    # --- image-space variable: z2 ≈ x ---
    x_tv0 = x0.unsqueeze(1) if x0.dim() == 3 else x0
    z2 = TV.nabla(x_tv0)
    b2 = torch.zeros_like(z2)

    x = x0.clone()
    if xt is not None:
      xt_b = xt.unsqueeze(0) if xt.dim() == 3 else xt

    constr_er = np.zeros(num_iter + 1)
    rel_error = np.zeros(num_iter + 1)

    with torch.no_grad():
      Ax_amp = physics.A(x)
      constr_er[0] = (torch.linalg.vector_norm(Ax_amp - z, ord=2 )**2).item()
      rel_error[0] = 1.0

      if xt is not None:
        error = np.zeros(num_iter + 1)
        error[0] = ( torch.linalg.vector_norm(x - xt_b) / (torch.linalg.vector_norm(xt_b) + 1e-12) ).item()

      for ik in range(num_iter):
        # ---- z-update (amplitude space) ----
        Ax_amp = physics.A(x)
        z_input = (Ax_amp - b)

        # ---- Denoiser variable ----
        current_sigma = sigma1 

        # ---- Applying denoiser to each representation separately ----
        for j in range(z.shape[1]):
          z_j_input= z_input[:,j,:,:].unsqueeze(0)
          j_mask = y_amp[:,j, :, :].unsqueeze(0)
          z[:,j,:,:] = our_model(z_j_input, y_m=j_mask, sigma=current_sigma)
        if scale is not None:
          z = scale * z + (1.0 - scale) * z_input

        if regularized:
          x_tv = x.unsqueeze(1) if x.dim() == 3 else x
          g_tv = TV.nabla(x_tv)
          z2 = complex_TV_prox(g_tv - b2, gamma=gamma * alpha)
          b2 = b2 - g_tv - z2


        # ---- dual updates ----
        b = b - Ax_amp + z
        if regularized:
          b2 = b2 - g_tv + z2

        # ---- x-update ----
        x_old = x.clone()
        u1 = z - b
        if regularized:
          x_tv = x.unsqueeze(1) if x.dim() == 3 else x   # [B, 1, H, W]
          z2_tv = z2
          b2_tv = b2
          def tv_grad_term(x, z2, b2):
            x_tv = x.unsqueeze(1) if x.dim() == 3 else x   # only for TV
            return TV.nabla_adjoint(TV.nabla(x_tv) - z2 - b2)


          g_tv = TV.nabla(x_tv)                           
          grad_tv = TV.nabla_adjoint(g_tv - z2_tv - b2_tv)    
          grad_tv = grad_tv.squeeze(1) if x.dim() == 3 else grad_tv
          if mode == "TV":
            grad = lambda x: (B.adjoint(B.linear_forward(x) - u1 * complex_sign(B.linear_forward(x))) + alpha * tv_grad_term(x, z2, b2).squeeze(1))
            x = grad_descent_new(x0= x, y=u1, num_subit=num_subit, grad=grad, a = spec_norm**2 + 8*alpha)
          elif mode == "Tikhonov":
            grad = lambda x: B.adjoint(B.linear_forward(x) - u1 * complex_sign(B.linear_forward(x))) + alpha * x
            x = grad_descent_new(x0= x, y=u1, num_subit=num_subit, grad=grad, a = spec_norm**2 + alpha*1)
        else:
          grad = lambda x: B.adjoint(B.linear_forward(x) - u1 * complex_sign(B.linear_forward(x)))
          x = grad_descent_new(x0= x, y=u1, num_subit=num_subit, grad=grad, a = spec_norm**2)


        # ---- Diagnostic and Preparation for early stopping ----
        if xt is not None:
          error[ik + 1] = p_loss(x.abs(), xt.abs()).item()

        rel_change = torch.linalg.vector_norm(x - x_old) / (torch.linalg.vector_norm(x) + 1e-6)
        
        constr_er[ik + 1] = (torch.linalg.vector_norm(Ax_amp - z)**2).item()
        rel_error[ik + 1] = rel_change.item()

        # ---- Verbose chunk ----
        if verbose and (ik % 100 == 0 or ik % num_iter == 0):
          msg = f"Iteration {ik}: constr={constr_er[ik+1]:.4e}"
          if xt is not None:
            PSNR_phase = p_loss_phase(x.unsqueeze(0), xt.unsqueeze(0)).item()
            x_corrected = p_loss_phase._align_global_phase(x, xt)
            msg += f",  rel. change {rel_change:.4e} | PSNR_amp ={error[ik+1]:.5f} dB | PSNR_phase = {PSNR_phase:.5f} dB | SNR = {s_loss(x_corrected.unsqueeze(0), xt.unsqueeze(0)).item():.5f} dB"
          else:
            msg += f",  rel. change {rel_change:.4e}"

          print(msg)

        # ---- Early-stopping ----
        if rel_change < tol and ik > 0 and early_stop:
          if verbose: print(f"Early stopped at iteration {ik}")
          break

      if xt is not None:
        return x, constr_er, rel_error, error
      else:
        return x, constr_er, rel_error


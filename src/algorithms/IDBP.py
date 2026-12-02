import deepinv as dinv
import torch.nn as nn
import torch
import torch.nn.functional as F

p_loss = dinv.metric.PSNR()
ssim = dinv.metric.SSIM()
dtype = torch.float32


class IDBP(nn.Module):
  r"""
    This class computes the general IDBP for any linear operator based on the paper "Image Restoration by Iterative Denoising and Backward Projections" (Tom Tirer, Raja Giryes): https://arxiv.org/abs/1710.06647.
  """

  def __init__(self, args, physics, denoiser):
    super().__init__()
    self.physics = physics
    self.device = args.device
    self.denoiser = denoiser.to(self.device, dtype=dtype)

  def delta_tuning(self, x , y, delta, sigma):
    r"""
      This function determine whether delta satisfies constraint or not and needed to be update
    """  
    physics = self.physics

    upper_check = (1/sigma**2) * torch.norm(y-physics.A(x))**2
    lower_check = (1/(sigma+delta)**2) * torch.norm(physics.A_dagger(y-physics.A(x)))**2

    if lower_check > upper_check:
      return True
    else:
      return False
  
  def forward(self, y_m, sigma, delta, delta_step, max_iter, x_gt=None, verbose = False):
    r"""
      Note that this methods need an initilization. But in general, we choose the measurement as the init: https://arxiv.org/abs/1710.06647

      :param x_gt torch.Tensor: optional ground-truth image
    """
    y_m = y_m.to(self.device, dtype = dtype)
    if y_m.ndim==3:
      y_m = y_m.unsqueeze(0)

    y_k = self.physics.A_dagger(y_m).to(self.device, dtype = dtype)
    denoiser = self.denoiser
    delta = delta/255.
    delta_step = delta_step / 255.
    H = self.physics
    k = 0

    residuals = []
    psnr_all = []
    x_k = H.A_adjoint(y_m)

    while k < max_iter:
      
      with torch.enable_grad():
        x_old = x_k
        x_k = denoiser(y_k.float(), sigma+delta)
      x_k = x_k.detach()

      with torch.no_grad():
        y_k = H.A_dagger(y_m) + x_k - H.A_dagger(H.A(x_k))

        if k>0 and self.delta_tuning(x_k, y_m, delta, sigma):
          if verbose:
            print(f"Restart at {k}-th iteration due to violation of constraint")
          k = 0
          delta += delta_step
          y_k = self.physics.A_dagger(y_m) 
          continue
  
        if torch.linalg.norm(x_k - x_old) / (torch.linalg.norm(x_old)+1e-6) < 1e-5:
          break
        res = torch.linalg.norm(x_k - x_old) / (torch.linalg.norm(x_old)+1e-6)
        residuals.append(res)
      
        if x_gt is not None:
          psnr_per_iteration = p_loss(x_k, x_gt)
          psnr_all.append(psnr_per_iteration)
    
        k+=1
    
    if x_gt is None:
      return x_k, residuals
    else:
      return x_k, residuals, psnr_all

  def test(self, dataloader, sigma, max_iter, delta, delta_step, verbose = False, plot_results = False, save_dir=None):
    self.eval()
    self.denoiser.eval()
    #with torch.inference_mode():
    total_psnr = []
    total_ssim = []

    all_metrics = []

      # Note that the normal save dir is of this form SAVE_DIR = BASE_DIR / save_dir
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    for batch_idx, batch in enumerate(dataloader):
      x_b, y_b = batch
      x_b = x_b.to(self.device, dtype=dtype)
      y_b = y_b.to(self.device, dtype=dtype)
        
      rec_batch, residual_batch, psnr_batch_verlauf = self.forward(y_m=y_b, x_gt=x_b, sigma=sigma, delta=delta, delta_step=delta_step, max_iter=max_iter, verbose = verbose)
      if save_dir is not None:
          save_path = save_dir / f"recon_{batch_idx:04d}.pt"
          torch.save(rec_batch.detach().cpu(), save_path)
        
      ssim_batch = ssim(rec_batch, x_b).item()
      psnr_batch = p_loss(rec_batch, x_b).item()
      total_psnr.append(psnr_batch)
      total_ssim.append(ssim_batch)

      metric_batch = {'residual': torch.stack(residual_batch).cpu(), 'psnr': torch.stack(psnr_batch_verlauf).cpu()}
      all_metrics.append(metric_batch)


      if plot_results:
          # This chunk will plot all results in the whole given dataset
        dinv.utils.plot([x_b, y_b, rec_batch], ['Ground truth', 'No Learning', 'Reconstruction'],
                           subtitles = [
               "PSNR",
               f"{p_loss(x_b, y_b).item():.2f} dB",
               f"{p_loss(x_b, rec_batch).item():.2f} dB"
            ], figsize = (10,6),
            plot_inset=True,
            extract_loc=(0.25, 0.25), extract_size=0.25,
            inset_loc=(.75, .75),
            inset_size=0.4, tight = False )

    total_psnr = torch.tensor(total_psnr)
    total_ssim = torch.tensor(total_ssim)

    average_psnr = total_psnr.mean()
    std_psnr = total_psnr.std()
    average_ssim = total_ssim.mean()
    std_ssim = total_ssim.std()

    # Now save all the errors
    if save_dir is not None:
      error_dir = save_dir / "errors"
      error_dir.mkdir(parents=True, exist_ok=True)
      error_path = error_dir / "errors_verlauf.pt"
      torch.save(all_metrics, error_path)


    print(f'Reconstruction PSNR {average_psnr:.4f} dB +- {std_psnr:.4f} dB and SSIM {average_ssim:.4f} +- {std_ssim:.4f}')
    return {'eval_psnr': average_psnr, 'eval_psnr_std': std_psnr,
              'eval_ssim': average_ssim, 'eval_ssim_std': std_ssim}


#############
class Autotuned_IDBP(nn.Module):
  r"""
  This class computes the Auto-tuned IDBP specifically for deblurring task

  :param torch.Tensor h: blur kernel
  :param torch.Tensor y: noisy measurement
  :param torch.tensor sigma: noise_level
  :param float num_it: number of iterations
  :param nn.Module denoiser: Noise adaptive denoiser as Prior
  :param torch.tensor delta: correction term
  :param torch.tensor eps: regularization strength
  :param torch.tensor delta_eps: change of regularization strength
  :param torch.tensor t: ratio threshold for subproblem
  """
  def __init__ (self,args, h, denoiser, physics, delta):
    super().__init__()
    self.h = h
    #self.sigma = torch.tensor([sigma], device = args.device)
    self.delta = delta / 255.
    self.n_channels = args.n_channels
    self.denoiser = denoiser.to(args.device, dtype)
    self.img_size = args.img_size_test
    self.physics=physics
    self.device = args.device

    # We need to pad the kernel in time domain before transforming it...
    hh, hw = self.h.shape[-2:] # Take the width and height of the kernel
    h_s = torch.fft.ifftshift(self.h, dim=(-2, -1))

    # Zero-pad to match image size
    pad_h = self.img_size - hh
    pad_w = self.img_size - hw
    h_s = F.pad(h_s, (0, pad_w, 0, pad_h))
    self.h_s = h_s.to(self.device, dtype=dtype) 
    self.h_fft = torch.fft.fft2(h_s, dim = (-2, -1))


  def FFT_subproblem(self, y, x_iter, sigma, eps):
    r"""
      This method solves the subproblem of IDBP, which yields an iteration step for y
      efficiently for the Deblurring case with the FFT.

      Moreover this method also computes the RHS and LHS of the constraint for replacing
      the original operator-induced norm with the Euclidian norm
    """

    h_fourier = self.h_fft
    h_fourier = h_fourier.to(self.device)
    sigma = torch.as_tensor(sigma, device=self.device, dtype=dtype)
    delta = torch.as_tensor(self.delta, device=self.device, dtype=dtype)
    upper = torch.conj(h_fourier) 
    lower = torch.abs(h_fourier)**2+ eps*((sigma*255)**2)
    lower = lower.clamp(min=1e-12, max = None)
    g = upper/lower
    y_fourier = torch.fft.fft2(y, dim = (-2,-1))
    x_fourier = torch.fft.fft2(x_iter, dim = (-2,-1))

    g_input = g*(y_fourier - h_fourier * x_fourier)
    y_new = torch.fft.ifft2(g_input, dim = (-2,-1))

    y_new = y_new.real + x_iter

    Hx = torch.fft.ifft2(h_fourier*x_fourier).real

    # Compute the LHS and RHS of constraint
    eta_L =  (1/(sigma*255)**2) * (torch.norm(y-Hx)**2)   
    eta_R = (1/((sigma*255+ delta)**2))*(torch.norm(y_new - x_iter)**2) 

    return y_new, eta_L, eta_R

  def forward(self, y, num_it, sigma, eps=5e-4, delta_eps=1e-4, t=3, verbose=False, x_gt=None):
    self.denoiser.eval()

    denoiser = self.denoiser
    sigma = torch.tensor([sigma], device=self.device, dtype=dtype)
    delta = torch.as_tensor(self.delta, device=self.device, dtype=dtype)
    
    y_iter = y.clone().to(dtype)
    x_iter = self.physics.A_adjoint(y_iter).to(dtype)
    eps_iter = eps
    ik = 0
    residuals = []
    psnr_all = []

    while ik < num_it:
        sigma_curr = (sigma + delta).to(dtype)
        x_old = x_iter.detach() 
        with torch.enable_grad():
            x_in = x_iter.detach().requires_grad_(True)
            x_iter = denoiser(x_in.float(), sigma=sigma_curr)
        
        x_iter = x_iter.detach() 

        with torch.no_grad():
            y_iter, eta_L, eta_R = self.FFT_subproblem(y, x_iter, eps=eps_iter, sigma=sigma_curr)
            y_iter = y_iter.to(dtype)
            ratio = (eta_L / eta_R).item()

            if ik > 1 and ratio < t:
                eps_iter += delta_eps
                y_iter = y.clone()
                ik = 0
                if verbose:
                    print(f"Restart triggered | new eps = {eps_iter:.2e}")
                continue

            res = torch.linalg.norm(x_iter - x_old) / torch.linalg.norm(x_old)
            residuals.append(res)
            
            if x_gt is not None:
                psnr_verlauf = p_loss(x_iter, x_gt)
                psnr_all.append(psnr_verlauf)

            if torch.linalg.norm(x_iter - x_old) / (torch.linalg.norm(x_old) + 1e-6) < 1e-5:
                break

            if verbose and x_gt is not None:
                print(f"Iteration: {ik} Const. PSNR: {psnr_verlauf:.3f} with constraint: {ratio:.3f}")
        
        ik += 1

    if x_gt is not None:
        return x_iter, residuals, psnr_all
    else:
        return x_iter, residuals
    
  def test(self, dataloader, save_dir, num_it,sigma, eps = 5e-4, delta_eps = 1e-4, t = 3, verbose = False, plot_results = False):
    self.eval()
    self.denoiser.eval()
    total_psnr = []
    total_ssim = []

    metrics_all = []
    if save_dir is not None:
      save_dir.mkdir(parents=True, exist_ok=True)

    for batch_idx, batch in enumerate(dataloader):
        x_b, y_b = batch
        x_b = x_b.to(self.device)
        y_b = y_b.to(self.device) 
        
        rec_batch, residual_batch, psnr_batch_verlauf = self.forward(y=y_b, num_it=num_it,sigma=sigma, eps=eps, delta_eps=delta_eps,t=t, verbose=verbose, x_gt=x_b)
        if save_dir is not None:
          save_path = save_dir / f"recon_{batch_idx:04d}.pt"
          torch.save(rec_batch.detach().cpu(), save_path)
        
        ssim_batch = ssim(rec_batch, x_b).item()
        psnr_batch = p_loss(rec_batch, x_b).item()
        total_psnr.append(psnr_batch)
        total_ssim.append(ssim_batch)


        metric_batch = {'residual': torch.stack(residual_batch).cpu(), 'psnr': torch.stack(psnr_batch_verlauf).cpu()}
        metrics_all.append(metric_batch)


        if plot_results:
          dinv.utils.plot([x_b, y_b, rec_batch], ['Ground truth', 'No Learning', 'Reconstruction'],
                           subtitles = [
               "PSNR",
               f"{p_loss(x_b, y_b).item():.2f} dB",
               f"{p_loss(x_b, rec_batch).item():.2f} dB"
            ], figsize = (10,6),
            plot_inset=True,
            extract_loc=(0.25, 0.25), extract_size=0.25,
            inset_loc=(.75, .75),
            inset_size=0.4, tight = False )

    total_psnr = torch.tensor(total_psnr)
    total_ssim = torch.tensor(total_ssim)

    if save_dir is not None:
      error_dir = save_dir / "errors"
      error_dir.mkdir(parents=True, exist_ok=True)
      error_path = error_dir / "errors_verlauf.pt"
      torch.save(metrics_all, error_path)

    average_psnr = total_psnr.mean()
    std_psnr = total_psnr.std()
    average_ssim = total_ssim.mean()
    std_ssim = total_ssim.std()

    print(f'Reconstruction PSNR {average_psnr:.4f} dB +- {std_psnr:.4f} dB and SSIM {average_ssim:.4f} +- {std_ssim:.4f}')
    return {'eval_psnr': average_psnr, 'eval_psnr_std': std_psnr,
              'eval_ssim': average_ssim, 'eval_ssim_std': std_ssim}

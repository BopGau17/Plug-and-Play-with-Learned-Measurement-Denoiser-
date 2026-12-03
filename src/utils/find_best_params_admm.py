from algo.PnP_ADMM import ADMM
from compare.sub_optim import sub_optim
import deepinv as dinv
import torch as torch

from utils.LPIPS import LPIPS

p_loss = dinv.metric.PSNR()
ssim = dinv.metric.SSIM()
#lpips = LPIPS(net_type='alex', device= args.device)  # LPIPS metric, using AlexNet as the backbone


# For the measurement denoiser only
def find_best_param_1(args, val_dataloader, physics, scale1_range, sigma1_range, our_model):
    r"""
        Simultaneously fine-tuning both parameters of the measurement denoiser.
    """
    
    best_psnr = -99
    best_ssim = -1

    best_scale1 = -1
    best_sigma1 = -1
    
    for scale1 in scale1_range:
        for sigma1 in sigma1_range:
            
            print(f'----- currently checking scale {scale1:4f} and sigma {sigma1:4f} -----')
            current_psnr = 0.
            current_ssim = 0.
            for batch_idx, batch in enumerate(val_dataloader):
                x_batch, y_batch = batch
                x_batch = x_batch.to(args.device)
                y_batch = y_batch.to(args.device)
                x0 = sub_optim(args, y_batch, physics, prior_init=args.tune_prior_init, max_iter=100, alpha=args.alpha_init)
            
                rec, constraint_err, construction_error, error_meas = ADMM(args, x0=x0, y_m=y_batch, num_iter=args.num_iter, 
                                                                num_subit=args.num_subit, scale = scale1, sigma1 = sigma1, physics = physics, model=our_model,
                                                                verbose = False,xt = x_batch, regularized = False)
                current_psnr += p_loss(x_batch, rec).item() 
                current_ssim += ssim(x_batch, rec).item()


            mean_psnr = current_psnr / len(val_dataloader.dataset)
            mean_ssim = current_ssim / len(val_dataloader.dataset)

            if mean_psnr > best_psnr and mean_ssim > best_ssim:
                best_psnr = mean_psnr
                best_ssim = mean_ssim
                best_scale1 = scale1
                best_sigma1 = sigma1

    print('Best scale1: ', best_scale1, ' best sigma1: ', best_sigma1 ,' with averaged PSNR: ', best_psnr, ' and averaged SSIM: ', best_ssim)
    return best_scale1, best_sigma1

import torch

def find_best_param_alpha(args, val_dataloader, scale1_range, sigma1_range, physics, alpha_range, our_model):
    r"""
        Fixed version: properly evaluates and tracks the best parameters inside the alpha loop.
    """
    lpips = LPIPS(net_type='alex', device=args.device)
    best_psnr = -99
    best_ssim = -1
    best_lpips = -1
    best_alpha = -1
    
    best_scale1 = -1
    best_sigma1 = -1
    
    for scale1 in scale1_range:
        for sigma1 in sigma1_range:
            for alpha in alpha_range:
                print(f'----- Currently testing on alpha={alpha} and scale1 {scale1} and sigma1 {sigma1} -----')
                current_psnr = 0.
                current_ssim = 0.
                current_lpips = 0. # Make sure to reset/accumulate properly if needed
                
                for batch_idx, batch in enumerate(val_dataloader):
                    x_batch, y_batch = batch
                    x_batch = x_batch.to(args.device)
                    y_batch = y_batch.to(args.device)  

                    x0 = sub_optim(args, y_batch, physics=physics, prior_init=args.tune_prior_init, max_iter=1000, alpha=args.alpha_init)

                    rec_batch, constr_err_batch, error_batch, psnr_batch = ADMM(
                        args, x0=x0, y_m=y_batch, num_iter=args.num_iter,
                        num_subit=args.num_subit, scale=scale1, sigma1=sigma1, 
                        physics=physics, model=our_model, verbose=False, 
                        xt=x_batch, prior_mode=args.prior_mode, alpha=alpha, 
                        regularized=True, denoiser=None
                    )
                    current_psnr += p_loss(rec_batch, x_batch).item() 
                    current_ssim += ssim(rec_batch, x_batch).item()

                    if args.n_channels == 1:
                        rec_rep = rec_batch.repeat(1, 3, 1, 1).to(args.device)
                        x_batch_rep = x_batch.repeat(1, 3, 1, 1).to(args.device)
                    else:
                        rec_rep = rec_batch
                        x_batch_rep = x_batch

                    current_lpips += lpips(rec_rep, x_batch_rep).item()
        
                # Average over the dataset length (or number of batches depending on how your dataloader is set up)
                mean_psnr = current_psnr / len(val_dataloader) # or len(val_dataloader.dataset)
                mean_ssim = current_ssim / len(val_dataloader)
                mean_lpips = current_lpips / len(val_dataloader)

                print(
                    f"scale1={scale1:.4f}, sigma1={sigma1:.4f}, "
                    f"alpha={alpha:.4f} | "
                    f"PSNR={mean_psnr:.4f}, "
                    f"SSIM={mean_ssim:.4f}, "
                    f"LPIPS={mean_lpips:.4f}",
                    flush=True
                )
                
                # FIX: Check and update best metrics INSIDE the alpha loop
                if mean_psnr > best_psnr:
                    best_psnr = mean_psnr
                    best_ssim = mean_ssim
                    best_lpips = mean_lpips

                    best_alpha = alpha
                    best_scale1 = scale1
                    best_sigma1 = sigma1

                    print(
                        f"NEW BEST: PSNR={best_psnr:.4f}, "
                        f"SSIM={best_ssim:.4f}, LPIPS={best_lpips:.4f} | "
                        f"scale1={best_scale1:.4f}, "
                        f"sigma1={best_sigma1:.4f}, alpha={best_alpha:.4f}",
                        flush=True
                    )

    print('Best regularization strength: ', best_alpha, ' and best scale1: ', best_scale1, ' and best sigma1: ', best_sigma1, ' with averaged PSNR: ', best_psnr, ' and averaged SSIM: ', best_ssim, ' and averaged LPIPS: ', best_lpips)
    return best_alpha, best_scale1, best_sigma1


import torch


def find_best_param_2(
    args,
    num_iter,
    num_subit,
    val_dataloader,
    physics,
    scale2_range,
    sigma2_range,
    scale1_range,
    sigma1_range,
    denoiser,
    our_model,
):
  lpips = LPIPS(net_type="alex", device=args.device)
  best_psnr = -float("inf")
  best_ssim = -1
  best_lpips = -1

  best_scale2 = -1
  best_sigma2 = -1
  best_sigma1 = -1
  best_scale1 = -1

  # Wrap entire search in no_grad to prevent GPU memory leaks and OOM crashes
  with torch.no_grad():
    for scale1 in scale1_range:
      for sigma1 in sigma1_range:
        for scale2 in scale2_range:
          for sigma2 in sigma2_range:

            print(
                f"----- currently checking scale1 {scale1:4f} and sigma1"
                f" {sigma1:4f} with scale2 {scale2:4f} and sigma2 {sigma2:4f}"
                " -----"
            )
            current_psnr = 0.0
            current_ssim = 0.0
            current_lpips = 0.0
            num_samples = 0

            for batch_idx, batch in enumerate(val_dataloader):
              x_batch, y_batch = batch
              x_batch = x_batch.to(args.device)
              y_batch = y_batch.to(args.device)
              batch_size = x_batch.size(0)
              num_samples += batch_size

              x0 = sub_optim(
                  args,
                  y_batch,
                  physics,
                  prior_init=args.tune_prior_init,
                  max_iter=100,
                  alpha=args.alpha_init,
              )

              rec, constraint_err, construction_error, error_meas = ADMM(
                  args,
                  x0=x0,
                  y_m=y_batch,
                  num_iter=args.num_iter,
                  num_subit=args.num_subit,
                  prior_mode="pretrained",
                  scale=scale1,
                  sigma1=sigma1,
                  physics=physics,
                  model=our_model,
                  scale2=scale2,
                  sigma2=sigma2,
                  denoiser=denoiser,
                  verbose=False,
                  xt=x_batch,
                  regularized=True,
              )

              # Multiply by batch_size if your loss functions return batch averages
              current_psnr += p_loss(x_batch, rec).item() * batch_size
              current_ssim += ssim(x_batch, rec).item() * batch_size

              if args.n_channels == 1:
                rec_rep = rec.repeat(1, 3, 1, 1).to(args.device)
                x_batch_rep = x_batch.repeat(1, 3, 1, 1).to(args.device)
              else:
                rec_rep = rec
                x_batch_rep = x_batch

              current_lpips += lpips(x_batch_rep, rec_rep).item() * batch_size

            mean_psnr = current_psnr / num_samples
            mean_ssim = current_ssim / num_samples
            mean_lpips = current_lpips / num_samples

            print(
                f"----- For scale1 {scale1:4f} and sigma1 {sigma1:4f} with"
                f" scale2 {scale2:4f} and sigma2 {sigma2:4f} we get PSNR:"
                f" {mean_psnr:4f} and SSIM: {mean_ssim:4f} and LPIPS:"
                f" {mean_lpips:4f} -----"
            )

            # Prevent NaN/Inf propagation from crashing the comparison
            if torch.isnan(torch.tensor(mean_psnr)) or torch.isinf(
                torch.tensor(mean_psnr)
            ):
              print(
                  "Warning: NaN or Inf detected in mean_psnr, skipping this"
                  " combination."
              )
              continue

            if mean_psnr > best_psnr:
              best_psnr = mean_psnr
              best_ssim = mean_ssim
              best_lpips = mean_lpips

              best_scale1 = scale1
              best_sigma1 = sigma1
              best_scale2 = scale2
              best_sigma2 = sigma2

  print(
      "Best scale1: ",
      best_scale1,
      "and best sigma1: ",
      best_sigma1,
      " Best scale2: ",
      best_scale2,
      "and best sigma2: ",
      best_sigma2,
      " with averaged PSNR: ",
      best_psnr,
      " and averaged SSIM: ",
      best_ssim,
      " and averaged LPIPS: ",
      best_lpips,
  )
  return best_scale1, best_sigma1, best_scale2, best_sigma2
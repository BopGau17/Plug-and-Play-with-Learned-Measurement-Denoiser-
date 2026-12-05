import torch
import deepinv as dinv
import numpy as np

# NOTE: for second phase training
class Trainer_p2(dinv.Trainer):
    """
    Custom trainer since we need to pass y as a variable y_m in each forward pass as well. This class inherits from its parent class dinv.Trainer
    We only listed additional parameters

    :param max_noise float: maximal noise for the generation during training
    :param min_noise float: minimal noise for the generation during training
    :param noise_step float: step needed to generate equidistant noise grid for the evaluation phase
    """

    def __init__(self, max_noise, min_noise, noise_step, use_bias, max_pixel = 1.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_noise_level = float(min_noise)
        self.max_noise_level = float(max_noise)
        self.noise_step = float(noise_step)
        if self.min_noise_level < 0 or self.max_noise_level <= self.min_noise_level:
            raise ValueError("Noise bounds must satisfy 0 <= min_noise < max_noise.")
        if self.noise_step <= 0:
            raise ValueError("noise_step must be strictly positive.")
        if max_pixel <= 0:
            raise ValueError("max_pixel must be strictly positive.")
        self.avg_sigma = (self.max_noise_level + self.min_noise_level) / 2
        self.eval_noise = torch.arange(self.min_noise_level, self.max_noise_level, self.noise_step)
        if self.eval_noise.numel() == 0:
            raise ValueError("The evaluation noise grid is empty; check min_noise, max_noise, and noise_step.")
        self.max_pixel = float(max_pixel)
        self.device = self.device if hasattr(self, "device") else (
            torch.device("cuda") if torch.cuda.is_available() else "cpu"
        )
        self.use_bias = use_bias

        print(f"Losses: {self.losses}")
        print(f"Noise range: [{self.min_noise_level:.3f}, {self.max_noise_level:.3f}]")

    def noise_gen(self, x, noise):
        noise_model_sub = dinv.physics.GaussianNoise(sigma = noise)
        noise_gen = dinv.physics.Denoising(noise_model = noise_model_sub, device = self.device)
        return noise_gen(x)


    def model_inference(self, y, physics, x=None, sigma =None, train=False, **kwargs):
       """
        Override the model_inference, otherwise the forward pass won't recognize y_m in each iteration
       """

       if x is None:
           raise ValueError("model_inference requires the input batch x.")
       batch_size = x.shape[0]
       if sigma is None:
           if train:
               sigma = torch.empty(batch_size, device = x.device).uniform_(self.min_noise_level, self.max_noise_level) 
           else: 
               sigma = torch.full((batch_size,), self.avg_sigma, device = x.device) 
       else:
           if not isinstance(sigma, torch.Tensor):
               sigma = torch.full((batch_size,), sigma, device=x.device, dtype=torch.float32)
           else:
               sigma = sigma.to(x.device)
    
       sigma_4d = sigma.view(-1, 1, 1, 1).expand(batch_size, 1, 1, 1).contiguous() 
       
       if self.use_bias:
           tau = (0.005 + 0.015 * torch.rand(batch_size, x.shape[1], 1, 1, device=x.device)) * sigma_4d
           bias = torch.randn(batch_size, x.shape[1], 1, 1, device=x.device) * tau
       else:
           bias = 0
       z = x + torch.randn_like(x) * sigma_4d + bias
       z = z.clamp(min=0.0, max = self.max_pixel)
       sigma_4d_rescaled = sigma_4d / self.max_pixel

       self.model.train() if train else self.model.eval()
       output = self.model(x = z, y_m = y, sigma= sigma_4d_rescaled)
       return output

    def compute_loss(self, physics, x, y, train=True, epoch=None, step=True, **kwargs):
        """
        Override compute_loss to add additional penalty term.
        In our case the data is of the form: x = (Ax) and y in data space

        If train = True, the model will be asked to denoise at a uniformly sampled noise level
        At evaluation time, the model denoises at different noise levels and the performance will be averaged across all noise level in the grid to find the best model
        """

        logs = {}
        self.optimizer.zero_grad(set_to_none=True)
        
        batch_size = x.shape[0]
        x_net = None
        
        if train:
            x_net = self.model_inference(x=x, y=y, physics = physics, train=True)
            loss_supervised = 0
            for l in self.losses:
                loss = l(x=x, x_net=x_net, y=y, physics=physics, model=self.model, epoch=epoch) 
                loss_supervised += loss.mean()

            loss_total = loss_supervised
       
        else: 
            with torch.no_grad():
                loss_total = 0
                num_levels = len(self.eval_noise)
                for current_noise in self.eval_noise:
                    x_net_grid = self.model_inference(x=x, y=y, physics = physics, sigma = current_noise, train=False)
                    loss_grid = 0
                    for l in self.losses:
                        loss = l(x=x, x_net=x_net_grid, y=y, physics=physics, model=self.model, epoch=epoch)  
                        loss_grid += loss.mean()

                    loss_total += loss_grid
  
            loss_total /= num_levels

        if x_net is None:
            with torch.no_grad():
                x_net = self.model_inference(x = x, y = y,sigma = self.avg_sigma, physics = physics, model = self.model, epoch=epoch, train = False)

        # ---- Update metrics ----
        metric = self.logs_total_loss_train if train else self.logs_total_loss_eval
        metric.update(loss_total.item())
        logs[f"SupervisedLoss"] = loss_total.item()

        if train:
            loss_total.backward()
            norm = self.check_clip_grad()
            if norm is not None:
                logs["gradient_norm"] = self.check_grad_val.avg
            if step:
                self.optimizer.step() 
                
        return loss_total, x_net, logs

# NOTE: for third phase training
class Reg_Trainer(dinv.Trainer):
    """
    Custom trainer for training with Regularization and custom load_best_model. Modified based on training script of Dr. Oleh Melnyk.
    """

    def __init__(self, min_noise, max_noise, noise_step, max_pixel=1.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_noise_level = float(min_noise)
        self.max_noise_level = float(max_noise)
        self.noise_step = float(noise_step)
        if self.min_noise_level < 0 or self.max_noise_level <= self.min_noise_level:
            raise ValueError("Noise bounds must satisfy 0 <= min_noise < max_noise.")
        if self.noise_step <= 0:
            raise ValueError("noise_step must be strictly positive.")
        if max_pixel <= 0:
            raise ValueError("max_pixel must be strictly positive.")
        self.avg_sigma = (self.max_noise_level + self.min_noise_level) / 2
        self.max_pixel = float(max_pixel)
        self.eval_noise = torch.arange(self.min_noise_level, self.max_noise_level, self.noise_step)
        if self.eval_noise.numel() == 0:
            raise ValueError("The evaluation noise grid is empty; check min_noise, max_noise, and noise_step.")

    def model_inference(self, y, physics, x=None, sigma=None, train=False, **kwargs):
       if x is None:
           raise ValueError("model_inference requires the input batch x.")
       batch_size = x.shape[0]

       if sigma is None:
            if train:
                sigma = torch.empty(batch_size, device=x.device).uniform_(self.min_noise_level, self.max_noise_level)
            else:
                sigma = torch.full((batch_size,), self.avg_sigma, device=x.device)
       else:
           if not isinstance(sigma, torch.Tensor):
                sigma = torch.full((batch_size,), sigma, device=x.device, dtype=torch.float32)
           else:
               sigma = sigma.to(x.device)
        
       sigma_4d = sigma.view(-1, 1, 1, 1).expand(batch_size, 1, 1, 1)
       z = x + torch.randn_like(x) * sigma_4d
       sigma_4d_rescaled = sigma_4d / self.max_pixel
        
       self.model.train() if train else self.model.eval() 
       return self.model(x=z, y_m=y, sigma=sigma_4d_rescaled)

    def compute_loss(self, physics, x, y, train=True, epoch=None, step=True, **kwargs):
        logs = {}
        self.optimizer.zero_grad()
        batch_size = x.shape[0]
        loss_total = 0

        if train:
            current_noise = torch.empty(batch_size, device=x.device).uniform_(self.min_noise_level, self.max_noise_level)
            x_net = self.model_inference(x=x, y=y, physics=physics, sigma=current_noise, train=True)
            current_noise_4d = current_noise.view(-1, 1, 1, 1).expand(batch_size, 1, 1, 1)
            
            for k, l in enumerate(self.losses):
                loss = l(x=x, x_net=x_net, y=y, physics=physics, model=self.model, sigma=current_noise_4d, epoch=epoch)
                loss_total += loss.mean()
                if l.__class__.__name__ == "JacobianLoss":
                    with torch.no_grad():
                        spec_norms = l.raw_jacobian_norm(x_net=x_net, x=x, y=y, sigma=current_noise_4d, physics=physics, model=self.model)
                    logs["SpectralNorm_mean"] = spec_norms.mean().item()
                    logs["SpectralNorm_max"] = spec_norms.max().item()

                if len(self.losses) > 1 and self.verbose_individual_losses:
                    meters = self.logs_losses_train[k]
                    meters.update(loss.detach().cpu().numpy())
                    logs[loss.__class__.__name__] = meters.avg

            loss_total.backward()
            norm = self.check_clip_grad()
            if norm is not None:
                logs["gradient_norm"] = self.check_grad_val.avg
            if step:
                self.optimizer.step() 

        else: 
            with torch.no_grad():
                loss_total = 0
                spec_norms_epoch = []
                for current_noise in self.eval_noise:
                    current_noise = current_noise.to(x.device)
                    x_net_grid = self.model_inference(x=x, y=y, physics=physics, sigma=current_noise, train=False)
                    current_noise_4d = current_noise.view(-1, 1, 1, 1).expand(batch_size, 1, 1, 1)
                    
                    loss_grid = 0
                    for k, l in enumerate(self.losses):
                        loss = l(x=x, x_net=x_net_grid, y=y, physics=physics, sigma=current_noise_4d, model=self.model, epoch=epoch)
                        loss_grid += loss.mean()

                        if l.__class__.__name__ == "JacobianLoss":
                            spec_norms = l.raw_jacobian_norm(x_net=x_net_grid, x=x, y=y, sigma=current_noise_4d, physics=physics, model=self.model)
                            spec_norms_epoch.append(spec_norms.mean().item())

                    loss_total += loss_grid
                    del x_net_grid

                loss_total = loss_total / len(self.eval_noise)
                if spec_norms_epoch:
                    logs["SpectralNorm_eval"] = np.mean(spec_norms_epoch)
       
        with torch.no_grad():
            x_net = self.model_inference(x=x, y=y, sigma=self.avg_sigma, physics=physics, model=self.model, epoch=epoch, train=False)
            
        meters = self.logs_total_loss_train if train else self.logs_total_loss_eval
        meters.update(loss_total.item())
        logs[f"TotalLoss"] = meters.avg

        return loss_total, x_net, logs

    def load_best_model(self, folder, jac_norm, alpha, val_dataloader, n_images_val, verbose=False, jac_norm_tensor=None):
        if type(self.physics) is not list:
            self.physics = [self.physics]

        metric = dinv.loss.metric.PSNR()
        step = self.ckp_interval
        list_epochs = step * np.arange(self.epochs // step - 1) + step
        list_epochs = np.unique(np.append(list_epochs, self.epochs - 1))

        n = len(list_epochs)
        if n == 0:
            raise RuntimeError("No checkpoint epochs were selected for validation.")
        if n_images_val <= 0:
            raise ValueError("n_images_val must be strictly positive.")

        tot_batches = int(np.ceil(n_images_val / val_dataloader.batch_size))
        val_loss = torch.zeros((n))
        psnrs = torch.zeros((n))
        reg_loss = torch.zeros((n))

        compute_jac = jac_norm_tensor is None
        if not compute_jac:
            reg_loss = jac_norm_tensor

        jac_loss_fn = None
        for l in self.losses:
            if l.__class__.__name__ == "JacobianLoss":
                jac_loss_fn = l
                break

        for i in range(n):
            ep = list_epochs[i]
            ckpt_path = folder / f"ckp_{ep}.pth.tar"
            self.load_model(ckpt_path)
            self.model.eval()
            self.model.alpha = alpha
            iterators = [iter(val_dataloader)]

            val_loss_total = 0.0
            psnr_cur = 0.0
            samples_seen = 0
            max_jac_per_noise = {float(n): 0.0 for n in self.eval_noise}

            for _ in range(tot_batches):
                x, y, physics_cur = self.get_samples(iterators, 0)
                
                samples_seen += x.shape[0]
                for noise_curr in self.eval_noise:
                    noise_curr = noise_curr.to(x.device)
                    noise_4d = noise_curr.view(-1, 1, 1, 1).expand(x.shape[0], 1, 1, 1)

                    x_net = self.model_inference(x=x, y=y, sigma=noise_curr, physics=physics_cur, train=False)
                    loss = self.losses[0](x=x, x_net=x_net, y=y, physics=physics_cur, model=self.model, epoch=ep)
                    val_loss_total += loss.detach().sum()

                    ps = metric(x_net, x)
                    psnr_cur += ps.detach().sum()

                    if compute_jac and jac_loss_fn is not None:
                        loss_jac = jac_loss_fn.raw_jacobian_norm(x=x, x_net=x_net, y=y, physics=physics_cur, sigma=noise_4d, model=self.model, epoch=ep)
                        current_max = loss_jac.detach().max().item()
                        noise_key = float(noise_curr.item())
                        max_jac_per_noise[noise_key] = max(max_jac_per_noise[noise_key], current_max)
                
            if compute_jac and jac_loss_fn is not None:
                reg_loss[i] = torch.tensor(list(max_jac_per_noise.values())).mean()
            
            if samples_seen == 0:
                raise RuntimeError("The validation dataloader produced no samples.")
            val_loss_total = val_loss_total / len(self.eval_noise)
            psnr_cur = psnr_cur / len(self.eval_noise)

            val_loss[i] = val_loss_total / samples_seen
            psnrs[i] = psnr_cur / samples_seen

        if jac_loss_fn is not None:
            feasible = reg_loss < jac_norm
            if not torch.any(feasible):
                raise RuntimeError(
                    f"No checkpoint satisfies the Jacobian constraint reg_loss < {jac_norm}."
                )
            psnrs[~feasible] = -torch.inf

        max_idx = torch.argmax(psnrs)
        ep = int(list_epochs[max_idx].item())
        best_ckpt_path = folder / f"ckp_{ep}.pth.tar"
        self.load_model(best_ckpt_path)

        if verbose:
            print('Best model with norm(Jac) <', jac_norm, ' epoch:', ep, ' L2 loss:', val_loss[max_idx].item(), 'PSNR: ', psnrs[max_idx].item(), 'Jac_norm_max: ', (reg_loss[max_idx]).item())

        self.model.alpha = alpha
        return self.model, reg_loss
    
    def test(self, physics, test_loader, epoch=None, **kwargs):
        self.model.eval()
        logs = {}
        device = next(self.model.parameters()).device
        psnr_all = torch.zeros((len(self.eval_noise)), device=device)
        spec_norm_all = torch.zeros((len(self.eval_noise)), device=device)
        metric = dinv.loss.metric.PSNR()

        jac_loss_fn = None
        for l in self.losses:
            if l.__class__.__name__ == "JacobianLoss":
                jac_loss_fn = l
                break

        with torch.no_grad():
            for i, noise_curr in enumerate(self.eval_noise):
                noise_curr = noise_curr.to(device)
                total_psnr = 0.0
                total_spec = 0.0
                total_samples = 0
                noise_curr_4d = noise_curr.view(-1, 1, 1, 1)

                for j, (x, y) in enumerate(test_loader):
                    x = x.to(device)
                    y = y.to(device)
                    batch_size = x.shape[0]
                    noise_batch_4d = noise_curr_4d.expand(batch_size, 1, 1, 1)
                    z = x + torch.randn_like(x) * noise_batch_4d
                    sigma_4d_rescaled = noise_batch_4d / self.max_pixel
                    x_net = self.model(x=z, y_m=y, sigma=sigma_4d_rescaled)

                    batch_psnr = metric(x_net, x).mean().item()
                    total_psnr += batch_psnr * batch_size

                    if jac_loss_fn is not None:
                        spec_norms = jac_loss_fn.raw_jacobian_norm(
                            x_net=x_net, x=x, y=y, sigma=noise_batch_4d, physics=physics, model=self.model, z=z
                        )
                        total_spec += spec_norms.mean().item() * batch_size

                    total_samples += batch_size
                
                if total_samples == 0:
                    raise RuntimeError("The test dataloader produced no samples.")
                noise_avg_psnr = total_psnr / total_samples
                psnr_all[i] = noise_avg_psnr
                logs[f"PSNR_{noise_curr.item():.4f}"] = noise_avg_psnr

                if jac_loss_fn is not None:
                    noise_avg_spec = total_spec / total_samples
                    spec_norm_all[i] = noise_avg_spec
                    logs[f"SpectralNorm_{noise_curr.item():.4f}"] = noise_avg_spec

        logs["PSNR_avg"] = psnr_all.mean().item()
        logs["PSNR_std"] = psnr_all.std().item()

        if jac_loss_fn is not None:
            logs["SpectralNorm_avg"] = spec_norm_all.mean().item()
            logs["SpectralNorm_max"] = spec_norm_all.max().item()

        return logs


# NOTE: for training a denoiser as PRE-PROCESSING step
class GaussianDRUNetTrainer(dinv.Trainer):
    """
    Custom trainer for DRUNet where data is provided as pre-existing (x, y) pairs.
    It calculates the exact Gaussian noise level sigma per data point and feeds 
    a constant 4D noise map to the model. This is necessary, as DRUNet functions as a "non-blind" denoiser!
    
    :param max_pixel float: max pixel value for scaling noise (default 1.0)
    """
    def __init__(self, cfg, max_pixel=1.0, *trainer_args, **kwargs):
        super().__init__(*trainer_args, **kwargs)
        self.cfg = cfg
        self.max_pixel = max_pixel

    def model_inference(self, y, physics=None, x=None, train=False, params=None, **kwargs):
        """
        Calculates the noise level per image and passes it to DRUNet.
        """
        assert x is not None, "Ground truth 'x' is required to compute the noise level."
        
        noise_cfg = getattr(self.cfg, "noise", None)
        noise_mode = getattr(noise_cfg, "noise_mode", None) if noise_cfg is not None else None
        vary_noise = bool(getattr(noise_cfg, "vary_noise", False)) if noise_cfg is not None else False
        if noise_mode in ["Gaussian", "Rician"] and vary_noise:
            if params is None or "sigma" not in params:
                raise ValueError("Parameter 'sigma' must be provided in params when vary_noise is enabled.")
            sigma_scalar = torch.as_tensor(params["sigma"], device=y.device, dtype=y.dtype)
            if sigma_scalar.ndim == 0:
                sigma_scalar = sigma_scalar.expand(y.shape[0])
        else:
            noise = y - x
            sigma_scalar = torch.sqrt(torch.mean(noise ** 2, dim=[1, 2, 3]) + 1e-8)
        
        sigma_rescaled = sigma_scalar / self.max_pixel
        self.model.train() if train else self.model.eval()
  
        sigma = sigma_rescaled.view(-1, 1, 1, 1)

        output = self.model(y, sigma=sigma)
        
        return output

    def compute_loss(self, physics, x, y, train=True, epoch=None, **kwargs):
        """
        Safely computes loss, handles Mixed Precision (AMP) scaling, 
        and properly clips gradients to prevent explosion.
        """
        logs = {}
        self.optimizer.zero_grad(set_to_none=True)
        x_net = self.model_inference(y=y, x=x, physics=physics, train=train, **kwargs)

        loss_total = 0
        for l in self.losses:
            loss = l(x=x, x_net=x_net, y=y, physics=physics, model=self.model, epoch=epoch)
            loss_total += loss.mean()

        metric = self.logs_total_loss_train if train else getattr(self, "logs_total_loss_eval", None)
        if metric is not None:
            metric.update(loss_total.item())
        logs["SupervisedLoss"] = loss_total.item()
      
        if train:
            if getattr(self, "amp", False) and hasattr(self, "scaler") and self.scaler is not None:
                self.scaler.scale(loss_total).backward()
                if getattr(self, "clip_grad", None) is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss_total.backward()
                if getattr(self, "clip_grad", None) is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step() 
                
        return loss_total, x_net, logs

    

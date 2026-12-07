# We implement a function to fine tune the best regularization strength on a validation dataset for all methods
# as IDBP was proposed with an auto-tuned paradigm, we refrain from finding the best parameter for them

# We implement a function to fine tune the best regularization strength on a validation dataset for all methods
# as IDBP was proposed with an auto-tuned paradigm, we refrain from finding the best parameter for them

from timeit import default_timer as timer
import deepinv as dinv
import torch 
import numpy as np
from tqdm import tqdm
from models.IDBP import IDBP, Autotuned_IDBP
from algo.ADMM_Poisson import Poisson_ADMM
#from algo.MLEM import MLEM

from utils.compute_spectral_norm import compute_spectral_norm
from utils.LPIPS import LPIPS
from algo.B_PnP import B_PnP

p_loss = dinv.metric.PSNR()
m_loss = dinv.metric.SSIM()
s_loss = dinv.metric.SNR()
#lpips = LPIPS(net_type='alex', device= args.device)  # LPIPS metric, using AlexNet as the backbone

def sub_find_best_sigma(args, denoiser, physics, dataloader, noise_lvl_range, save_dir=None):
    r""" 
    This function simply finds the best denoising level for a pre-processing step!
    """
    best_PSNR = -99
    best_SSIM = -1

    best_noise = -1

    for noise_lvl in noise_lvl_range:
        # FIX: Reset accumulators for EACH noise level
        curr_psnr = 0
        curr_ssim = 0

        for x, y in dataloader:
            x = x.to(args.device)
            y = y.to(args.device)
            
            # x0 is the denoised measurement (\hat{y})
            x0 = denoiser(y, sigma=noise_lvl).to(args.device)
            
            # FIX: A measurement denoiser ALWAYS estimates the noiseless measurement (A @ x), 
            # even for deblurring. 
            noiseless = physics.A(x).to(args.device)
            
            if args.operation == ["CodedDiffraction"]:
                psnr_tune = s_loss(x0, noiseless).item()
            else:
                psnr_tune = p_loss(x0, noiseless).item()
            
            ssim_tune = m_loss(x0, noiseless).item()

            curr_psnr += psnr_tune
            curr_ssim += ssim_tune
            
        curr_psnr = curr_psnr / len(dataloader)
        curr_ssim = curr_ssim / len(dataloader)

        if curr_psnr > best_PSNR:
            best_PSNR = curr_psnr
            best_SSIM = curr_ssim
            best_noise = noise_lvl
            
        print('Noise level ', noise_lvl, 'PSNR: ', curr_psnr, ' SSIM: ', curr_ssim)

    print('Best Noise level ', best_noise, ' PSNR: ', best_PSNR, ' Best SSIM: ', best_SSIM)
    return best_noise


def find_best_parameter_lambd(args, iteration, data_fidelity, prior, dataloader,
                               physics, lamb_reg_range, stepsize_range = None, sigma=None,
                               save_dir = None, g_first=False, bkg=2e-2):
    r""" 
        This function find the best parameters for the chosen algorithms with given data fidelity and prior. 
        within a given range of regularization strength. This function was inspired by the notebook from Dr. Melnyk
        and was adapted in a more general case.
    
        :param iteration str: an optimization method for the problem
        :param data_fidelity dinv.optim.DataFidelity: data fidelity term for the problem
        :param prior dinv.optim.Prior: Prior term for the problem
        :param physics dinv.physics.Physics: forward operator
        :param dataloader dinv.data.DataLoader: validation dataloader
        :param save_label str:path to save the evaluation
        :param lamb_reg_range list: range of regularization strength to test on
        :param stepsize_range list: range of step sizes to test on
    """
    lpips = LPIPS(net_type='alex', device= args.device)

    best_PSNR = -99
    best_SSIM = -1
    best_LPIPS = -1

    best_lambda = -1
    best_stepsize=-1
    total_time = 0
    best_time = 0

    #if args.operation == "Deblurring":
    #    spec_norm = compute_spectral_norm(kernel, args.img_size)
    #else:   
    sample = dataloader.dataset[0][0].to(args.device)
    if sample.dim() == 2:
        sample = sample.unsqueeze(0).unsqueeze(0)   # H,W -> 1,1,H,W
    elif sample.dim() == 3:
        sample = sample.unsqueeze(0)                # C,H,W -> 1,C,H,W
    spec_norm = physics.compute_norm(torch.rand_like(sample), verbose = False, max_iter=10000, squared = True).item()

    if iteration == "ADMM" or stepsize_range is None:  
        stepsize_candidates = [1 / (1.1*spec_norm)]
    else:
        stepsize_candidates = stepsize_range


    if iteration in ["MD", "PMD"]:
        bregman_potential = dinv.optim.BurgEntropy()
    else:
        bregman_potential=None



    if args.fidelity_mode == "Poisson" and args.conv_prior_mode == "TV":
        for lambda_reg in lamb_reg_range:
            # Firstly define the parameter dictionary

            psnr_tune = 0
            ssim_tune = 0
            for x, y in dataloader:
                y = y.to(args.device)
                x = x.to(args.device)

                x0 = physics.A_adjoint(y).clamp(min=0, max=1.0)

                rec_batch, error_batch =  Poisson_ADMM(args, x0=x0, y=y, num_iter=args.conv_max_iter_ft,
                                              num_subit=5, physics=physics, bkg = bkg, 
                                               early_stop =True, verbose = False,xt = x, tol=5e-6,
                                               prior_mode=args.conv_prior_mode, alpha=lambda_reg ,regularized = True)
                psnr_tune += p_loss(rec_batch, x).item()
                ssim_tune += m_loss(rec_batch, x).item()

            psnr_tune = psnr_tune / len(dataloader)
            ssim_tune = ssim_tune / len(dataloader)

            if psnr_tune > best_PSNR:
                best_PSNR = psnr_tune
                best_SSIM = ssim_tune
                best_lambda = lambda_reg
                
                print(
                f"NEW BEST: PSNR={best_PSNR:.4f}, "
                f"SSIM={best_SSIM:.4f}| "
                f"lambda={best_lambda:.4f}, ",
                flush=True
                )

        print('Best Lambda ', best_lambda, 'PSNR: ', best_PSNR, ' and  Best SSIM: ', best_SSIM)

        return {"Best_PSNR": best_PSNR, "Best_SSIM": best_SSIM, "Best_lambda": best_lambda}
                
    else:
        for lambda_reg in lamb_reg_range:
            for stepsize in stepsize_candidates:
                params_algo = {
            # As we are only using ADMM for the Gaussian data-fidelity term, the only requirement is that: the lambda > \| A \|_2^2 where A is the linear Forward operator
            
            "stepsize": stepsize, # For the reference of convergence of Bregman Gradient Descent, see [HK+2023], section 4.3, page 7
            "g_param": None, # No noise level needed for fixed prior
            "lambda": float(lambda_reg), #torch.tensor([[lambda_reg]], dtype=torch.float32),
            "beta": 1.0}



        # custom_init is very important, since otherwise, the algorithm can diverge in the case of PoissonNoise!
                # custom_init is very important, since otherwise, the algorithm can diverge in the case of PoissonNoise!
            def custom_init(y, physics):
                x0 = physics.A_adjoint(y).clamp(min=0, max=1.0)
                z0 = y.clone()
                return x0, z0

            model = dinv.optim.optim_builder(
            iteration=iteration,
            prior=prior,
            g_first=g_first, 
            data_fidelity=data_fidelity,
            max_iter=args.conv_max_iter_ft,
            params_algo = params_algo,
            crit_conv = "residual",
            thres_conv=1e-5,
            custom_init = custom_init,
            bregman_potential=bregman_potential,
            verbose=False
            ).eval()
            #model.eval()

            start = timer()
            result = dinv.training.test(
                model=model,
                test_dataloader=dataloader,
                physics=physics,
                device=args.device,
                plot_images=False,
                save_folder= None, # For fine-tuning, we don't need to save the results, so we set this as None
                plot_convergence_metrics=False,
                metrics= [dinv.metric.PSNR(), dinv.metric.SSIM(), LPIPS(net_type='alex', device= args.device)],
                verbose=True
            )
            time = timer() - start
            total_time += time
            
            print(' Lambda ', lambda_reg, ' PSNR: ', result["PSNR"], ' Time: ', time)
        
            if result["PSNR"] > best_PSNR:
                    best_PSNR = result["PSNR"]
                    best_SSIM = result["SSIM"]
                    best_LPIPS = result["LPIPS"]

                    best_lambda = lambda_reg
                    best_stepsize = stepsize
                    best_time = time
                    print(
                f"NEW BEST: PSNR={best_PSNR:.4f}, "
                f"SSIM={best_SSIM:.4f}| LPIPS={best_LPIPS:.4f} | "
                f"lambda={best_lambda:.4f}, "
                f"stepsize={best_stepsize:.4f}",
                flush=True
                )

                
        print('Best Lambda ', best_lambda, 'and Best step size:', best_stepsize , 'PSNR: ', best_PSNR, ' and  Best SSIM: ', best_SSIM, ' and Best LPIPS: ', best_LPIPS, ' with Best Time: ', best_time, ' Total time: ', total_time)

        return {"Best_PSNR": best_PSNR, "Best_SSIM": best_SSIM, "Best_LPIPS": best_LPIPS,
                "Best_lambda": best_lambda, "Best_stepsize": best_stepsize,
                "Best_time": best_time, "Total_time": total_time}



def find_best_parameter_noise(args, iteration, data_fidelity, prior, physics, dataloader,
                              noise_lvl_range, stepsize_range, save_dir=None):
    r""" 
        This function can be used to find the best noise level for the underlying denoiser. This function should only be used to learned prior
        For the convergence, see: https://arxiv.org/abs/2306.03466 [HK+2023]
    
        :param iteration str: an optimization method for the problem
        :param data_fidelity dinv.optim.DataFidelity: data fidelity term for the problem
        :param prior dinv.optim.Prior: Prior term for the problem
        :param physics dinv.physics.Physics: forward operator
        :param save_label str: path to save the evaluation
        :param noise_lvl_range list: range of noise levels for grid search
    """
    best_PSNR = -99
    best_SSIM = -1

    best_noise = -1
    best_stepsize = -1

    total_time = 0
    best_time = 0

    sample = dataloader.dataset[0][0].to(args.device)
    if sample.dim() == 2:
        sample = sample.unsqueeze(0).unsqueeze(0)   # H,W -> 1,1,H,W
    elif sample.dim() == 3:
        sample = sample.unsqueeze(0)                # C,H,W -> 1,C,H,W

    init_spec = torch.randn_like(sample).to(args.device)
    spec_norm = physics.compute_norm(init_spec, max_iter = 10000, tol=1e-6).item()
    alpha = 1.1*spec_norm

    if iteration in ["MD", "PMD"]:
        bregman_potential=dinv.optim.BurgEntropy()
    else:
        bregman_potential=None

    if stepsize_range is None or iteration=="ADMM":
        stepsize_candidates = [1/alpha]
    else:
        stepsize_candidates = stepsize_range

    for noise_lvl in noise_lvl_range:
        for stepsize in stepsize_candidates:
        # Firstly define the parameter dictionary
            params_algo = {
            "stepsize": stepsize, # For the reference of convergence of Bregman Gradient Descent, see [HK+2023], section 4.3, page 7
            "g_param": noise_lvl, # for PnP: noise_lvl needed
            "lambda": alpha if iteration =="ADMM" else 1.0, # By the notation of ADMM on deepinv, this will help us get the stepsize in ADMM = 1, effictively cancel out "our gamma"
            "beta": 1.0}

            # Secondly, define the corresponding model
            model = dinv.optim.optim_builder(
            iteration=iteration,
            prior=prior,
            g_first=args.g_first, 
            data_fidelity=data_fidelity,
            max_iter=args.conv_max_iter_ft,
            params_algo = params_algo,
            bregman_potential=bregman_potential,
            verbose=False
            ).eval()
            #model.eval()


            start = timer()
            result = dinv.training.test(
                model=model,
                test_dataloader=dataloader, # Evaluate on validation dataset
                physics=physics,
                device=args.device,
                plot_images=False,
                save_folder= save_dir, # Currently, we don't want to save validation metrics, but maybe later, so I let this open!
                plot_convergence_metrics=False,
                metrics = [dinv.metric.PSNR(), dinv.metric.SSIM()],
                verbose=True
            )
            time = timer() - start
            total_time += time
            
            print('Noise level ', noise_lvl, ' and Stepsize:', stepsize , 'PSNR: ', result["PSNR"], ' Time: ', time)
        
            if result["PSNR"] > best_PSNR and result["SSIM"] > best_SSIM:
                best_PSNR = result["PSNR"]
                best_SSIM = result["SSIM"]
                best_noise = noise_lvl
                best_stepsize = stepsize
                best_time = time

                print(
                f"NEW BEST: PSNR={best_PSNR:.4f}, "
                f"SSIM={best_SSIM:.4f}| "
                f"noise={best_noise:.4f}, stepsize={best_stepsize:.4f}",
                flush=True
                )

    print('Best Noise level ', best_noise, ' Best stepsize ', best_stepsize , ' PSNR: ', best_PSNR, ' Best Time: ', best_time, ' Total time: ', total_time)
    return {"Best_PSNR": best_PSNR, "Best_SSIM": best_SSIM, "Best_noise": best_noise, "Best_stepsize": best_stepsize, "Best_time": best_time, "Total_time": total_time}


def find_best_parameter_noise_BPnP(args, denoiser, physics, dataloader, max_iter,
                              noise_lvl_range, stepsize_range, save_dir=None):
    r""" 
        This function can be used to find the best noise level for the underlying denoiser. This function should only be used to learned prior
        For the convergence, see: https://arxiv.org/abs/2306.03466 [HK+2023]
    
        :param iteration str: an optimization method for the problem
        :param data_fidelity dinv.optim.DataFidelity: data fidelity term for the problem
        :param prior dinv.optim.Prior: Prior term for the problem
        :param physics dinv.physics.Physics: forward operator
        :param save_label str: path to save the evaluation
        :param noise_lvl_range list: range of noise levels for grid search
    """
    best_PSNR = -99
    best_SSIM = -1
    result_psnr = -1

    best_noise = -1
    best_stepsize = -1

    pbar = tqdm(dataloader, desc="Validation loss")

    for noise_lvl in noise_lvl_range:
        for stepsize in stepsize_range:
            PSNR_batch = 0
            SSIM_batch = 0

            for x_b, y_b in pbar:
                x_b = x_b.to(args.device)
                y_b = y_b.to(args.device)
                x0_b = physics.A_adjoint(y_b).to(args.device)
                rec_batch = B_PnP(x0 = x0_b, y= y_b, sigma = noise_lvl, physics = physics,
                                    denoiser = denoiser, verbose = False, xt = x_b, lamb = stepsize, tol = 1e-5, num_iter = max_iter)
                psnr_batch = p_loss(rec_batch, x_b).item()
                ssim_batch = m_loss(rec_batch, x_b).item()
                PSNR_batch += psnr_batch
                SSIM_batch += ssim_batch

                pbar.set_postfix(PSNR=f"{psnr_batch:.4f}", SSIM = f"{ssim_batch:.4f}", PSNR_no_learning=f"{p_loss(x0_b, x_b).item():.4f}", SSIM_no_learning=f"{m_loss(x0_b, x_b).item():.4f}")

            result_psnr = PSNR_batch / len(dataloader)
            result_ssim = SSIM_batch / len(dataloader)


            if result_psnr > best_PSNR:
                best_PSNR = result_psnr
                best_SSIM = result_ssim
                best_noise = noise_lvl
                best_stepsize = stepsize

                print(
                f"NEW BEST: PSNR={best_PSNR:.4f}, "
                f"SSIM={best_SSIM:.4f}| "
                f"noise={best_noise:.4f}, stepsize={best_stepsize:.4f}",
                flush=True
                )

            print('Noise level ', noise_lvl, 'and Stepsize: ', stepsize, ' PSNR: ', result_psnr, ' SSIM: ', result_ssim)

    return {"Best_PSNR": best_PSNR, "Best_SSIM": best_SSIM, "Best_noise": best_noise, "Best_stepsize": best_stepsize}


# Method for evaluation using fine-tuned parameter

def best_model_eval_lamb(args, iteration, data_fidelity, prior, lambda_reg, stepsize, dataloader,
                         physics, save_dir = None,  example_dataloader=None):
    r"""
        This function applies the tuned regularization parameter a chosen algorithm

        :param save_dir str: is now optional to be more flexible during the whole process
    """
    lpips = LPIPS(net_type='alex', device= args.device)
    p_loss = dinv.metric.PSNR()
    ssim = dinv.metric.SSIM()
    
    #if args.operation == "Deblurring":
    #    spec_norm = compute_spectral_norm(kernel, args.img_size)
    #else:   
    sample = dataloader.dataset[0][0].to(args.device) 
    if sample.dim() == 2:
        sample = sample.unsqueeze(0).unsqueeze(0)   # H,W -> 1,1,H,W
    elif sample.dim() == 3:
        sample = sample.unsqueeze(0)                # C,H,W -> 1,C,H,W

    spec_norm = physics.compute_norm(torch.rand_like(sample), max_iter=10000, tol=1e-6, verbose = False, squared = True).item()

    if iteration in ["MD", "PMD"]:
        bregman_potential=dinv.optim.BurgEntropy()
    else:
        bregman_potential=None

    params_algo = {
            "stepsize": stepsize,
            "g_param": None, # No noise level needed for fixed prior
            "lambda": float(lambda_reg), #torch.tensor([[lambda_reg]], dtype=torch.float32),
            "beta": 1.0}
    
    def custom_init(y, physics):
        x0 = physics.A_adjoint(y).clamp(min=1e-8, max = None)
        if iteration == "ADMM":
            z0 = y.clone()
            return x0, z0
        else:
            return x0
    

    model = dinv.optim.optim_builder(
            iteration=iteration,
            prior=prior,
            g_first=False, # For the conventional methods with non-learned prior
            data_fidelity=data_fidelity,
            max_iter=args.conv_max_iter,
            params_algo = params_algo,
            crit_conv="residual",
            custom_init=custom_init,
            thres_conv=1e-5,
            bregman_potential=bregman_potential,
            verbose=False
            ).eval()
            #model.eval()
            
    if save_dir is not None:    
        RESULT_DIR = save_dir / "Best"
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        RESULT_DIR_EX = save_dir / "Example" 
    else:
        RESULT_DIR = None
        RESULT_DIR_EX = None 

    total_psnr = []    
    total_ssim = []
    total_lpips = []

    all_metrics = []

    for batch_idx, batch in enumerate(dataloader):
        x_b, y_b = batch
        x_b = x_b.to(args.device)
        y_b = y_b.to(args.device) 
        
        rec_batch, metric_batch = model(y_b,x_gt = x_b, physics=physics, compute_metrics=True)
        metric_batch={k:v.detach().cpu() if torch.is_tensor(v) else v
                      for k,v in metric_batch.items()}

        if save_dir is not None:
          save_path = RESULT_DIR / f"recon_{batch_idx:04d}.pt"
          torch.save(rec_batch.detach().cpu(), save_path)
        psnr_batch = p_loss(rec_batch, x_b).item()
        ssim_batch = ssim(rec_batch, x_b).item()
        total_psnr.append(psnr_batch)
        total_ssim.append(ssim_batch)

        if args.n_channels == 1:
            # If we are dealing with grayscaled images, then we simply repeat the channels into three channels and feed it to the LPIPS metric
            rec_rep = rec_batch.repeat(1, 3, 1, 1).to(args.device)
            x_batch_rep = x_b.repeat(1, 3, 1, 1).to(args.device)
        else:
            rec_rep = rec_batch
            x_batch_rep = x_b
        lpips_batch = lpips(rec_rep, x_batch_rep).item()
        total_lpips.append(lpips_batch)

        all_metrics.append(metric_batch)
    
    total_psnr = torch.tensor(total_psnr)
    mean_psnr = total_psnr.mean().item()
    std_psnr = total_psnr.std().item()

    total_ssim = torch.tensor(total_ssim)
    mean_ssim = total_ssim.mean().item()
    std_ssim = total_ssim.std().item()

    total_lpips = torch.tensor(total_lpips)
    mean_lpips = total_lpips.mean().item()
    std_lpips = total_lpips.std().item()
    
    # Save the errors
    if save_dir is not None:
        ERROR_DIR = save_dir / "errors"
        ERROR_DIR.mkdir(parents=True, exist_ok=True)
        save_dir_error = ERROR_DIR / "errors_verlauf.pt"
        # save all the dicts belonging to each image in test_data
        torch.save(all_metrics, save_dir_error)
    if example_dataloader is not None:
        result_plt = dinv.training.test(
            model=model,
            test_dataloader=example_dataloader, # On example_dataloader instead
            physics=physics,
            device=args.device,
            plot_images=True,
            metrics=[p_loss, ssim],
            save_folder=RESULT_DIR_EX,
            plot_convergence_metrics=False,
            verbose=True)
    
    print('test PSNR: ', mean_psnr,  '+-', std_psnr,' dB ' , 'test SSIM: ', mean_ssim, '+-', std_ssim, 'test LPIPS: ', mean_lpips, '+-', std_lpips, '.')
    return { "Average PSNR": mean_psnr, "Std PNSR": std_psnr,
             "Average SSIM": mean_ssim, "Std SSIM": std_ssim,
             "Average LPIPS": mean_lpips, "Std LPIPS": std_lpips}


def best_model_eval_noise(args, iteration,data_fidelity, prior, noise_lvl, physics, stepsize,
                          dataloader, example_dataloader=None, save_dir=None):
    r"""
        This function applies the tuned regularization parameter a chosen algorithm
        New: now the model in the best_model_eval also accept custom initilization
    """
    p_loss = dinv.metric.PSNR()
    ssim = dinv.metric.SSIM()

    sample = dataloader.dataset[0][0].to(args.device)
    if sample.dim() == 2:
        sample = sample.unsqueeze(0).unsqueeze(0)   # H,W -> 1,1,H,W
    elif sample.dim() == 3:
        sample = sample.unsqueeze(0)                # C,H,W -> 1,C,H,W
    spec_norm = physics.compute_norm(torch.randn_like(sample), max_iter = 10000, tol=1e-6).item()
    alpha = 1.1*spec_norm  

    params_algo = {
            "stepsize": stepsize, # For the reference of convergence of Bregman Gradient Descent, see [HK+2023], section 4.3, page 7
            "g_param": noise_lvl, # for PnP: noise_lvl needed
            "lambda": alpha if iteration =="ADMM" else 1.0, # By the notation of ADMM on deepinv, this will help us get the stepsize in ADMM = 1, effictively cancel out "our gamma"
            "beta": 1.0}

    def custom_init(y, physics):
        x0 = physics.A_adjoint(y).clamp(min=1e-8, max=None)
        if iteration == "ADMM":
            z0 = torch.zeros_like(x0)
            return x0, z0
        else:
            return x0

    if iteration in ["MD", "PMD"]:
        bregman_potential=dinv.optim.BurgEntropy()
    else:
        bregman_potential=None        

    model = dinv.optim.optim_builder(
            iteration=iteration,
            prior=prior,
            g_first=args.g_first, 
            data_fidelity=data_fidelity,
            max_iter=args.conv_max_iter,
            custom_init = custom_init,
            params_algo = params_algo,
            early_stopping = True,
            crit_conv="residual",
            thres_conv=1e-5,
            bregman_potential=bregman_potential,
            verbose=False
            ).eval()
            #model.eval()

    if save_dir is not None:    
        RESULT_DIR = save_dir / "best"
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        RESULT_DIR_EX = RESULT_DIR/"EXAMPLE"
    else:
        RESULT_DIR = None
        RESULT_DIR_EX = None


    total_psnr = []  
    total_ssim = []  
    all_metrics= []
    for batch_idx, batch in enumerate(dataloader):
        x_b, y_b = batch
        x_b = x_b.to(args.device)
        y_b = y_b.to(args.device) 
        
        # This is new: now we also compute the metrics of the fixed point algorithm
        rec_batch, metric_batch = model(y_b, physics, x_gt=x_b, compute_metrics=True)

        metric_batch = {k: v.detach().cpu() if torch.is_tensor(v) else v 
                         for k,v in metric_batch.items()} # To be careful, we still save them as key: value, but detach the value and save them in CPU instead..
        
        if save_dir is not None:
          save_path = RESULT_DIR / f"recon_{batch_idx:04d}.pt"
          torch.save(rec_batch.detach().cpu(), save_path)
        psnr_batch = p_loss(rec_batch, x_b).item()
        ssim_batch = ssim(rec_batch, x_b).item()
        total_psnr.append(psnr_batch)
        total_ssim.append(ssim_batch)
        all_metrics.append(metric_batch)


    total_psnr = torch.tensor(total_psnr)
    mean_psnr = total_psnr.mean().item()
    std_psnr = total_psnr.std().item()

    total_ssim = torch.tensor(total_ssim)
    mean_ssim = total_ssim.mean().item()
    std_ssim = total_ssim.std().item()

    # Save the errors
    if save_dir is not None:
        ERROR_DIR = save_dir / "errors"
        ERROR_DIR.mkdir(parents=True, exist_ok=True)
        save_dir_error = ERROR_DIR / "errors_verlauf.pt"
        # save all the dicts belonging to each image in test_data
        torch.save(all_metrics, save_dir_error)

    if example_dataloader is not None:
        result_plt = dinv.training.test(
            model=model,
            test_dataloader=example_dataloader, # On example_dataloader instead
            physics=physics,
            device=args.device,
            plot_images=True,
            metrics=[dinv.metric.PSNR(), dinv.metric.SSIM()],
            save_folder=RESULT_DIR_EX,
            plot_convergence_metrics=False,
            verbose=True)
    
    print('test PSNR: ', mean_psnr,  '+-', std_psnr,' dB ' , 'test SSIM: ', mean_ssim, '+-', std_ssim, '.')
    return { "Average PSNR": mean_psnr, "Std PNSR": std_psnr,
             "Average SSIM": mean_ssim, "Std SSIM": std_ssim}


def best_model_eval_noise_BPnP(args, denoiser, noise_lvl, physics, stepsize, max_iter,
                          dataloader, example_dataloader=None, save_dir=None):
    r"""
        This function applies the tuned regularization parameter a chosen algorithm
        New: now the model in the best_model_eval also accept custom initilization
    """

    total_psnr = []  
    total_ssim = []  
    #all_metrics= []
    for batch_idx, batch in enumerate(dataloader):
        x_b, y_b = batch
        x_b = x_b.to(args.device)
        y_b = y_b.to(args.device) 
        x0_b = physics.A_adjoint(y_b).to(args.device)
        
        # This is new: now we also compute the metrics of the fixed point algorithm
        rec_batch = B_PnP(x0 = x0_b, y= y_b, physics=physics,
        sigma = noise_lvl, denoiser = denoiser, verbose = False, xt = x_b, lamb = stepsize, tol = 1e-5, num_iter = max_iter)
        psnr_batch = p_loss(rec_batch, x_b).item()
        ssim_batch = m_loss(rec_batch, x_b).item()
        total_psnr.append(psnr_batch)
        total_ssim.append(ssim_batch)

        if save_dir is not None:
          save_path = save_dir / f"recon_{batch_idx:04d}.pt"
          torch.save(rec_batch.detach().cpu(), save_path)

       # all_metrics.append(metric_batch)


    total_psnr = torch.tensor(total_psnr)
    mean_psnr = total_psnr.mean().item()
    std_psnr = total_psnr.std().item()

    total_ssim = torch.tensor(total_ssim)
    mean_ssim = total_ssim.mean().item()
    std_ssim = total_ssim.std().item()

    print('test PSNR: ', mean_psnr,  '+-', std_psnr,' dB ' , 'test SSIM: ', mean_ssim, '+-', std_ssim, '.')
    return { "Average PSNR": mean_psnr, "Std PNSR": std_psnr,
             "Average SSIM": mean_ssim, "Std SSIM": std_ssim}


##### The functions below are used for IDBP instead
 
def find_best_delta(args, dataloader, denoiser, physics):
    delta_range = np.arange(*args.delta_range)
    sigma_range = np.arange(0.01, 0.055, 0.01)
    best_PSNR = -99
    best_SSIM = -1

    best_delta = -1
    best_sigma = -1

    # Note that even though the paper claimed that their method has "minimal fine-tuning", in practice, the noise level remains UNKNOWN
    # thus to avoid any unfair comparison, we also fine-tune the noise level for the IDBP as well, even though in practice, this is not possible, but at least we can see how much performance gain we can get from this fine-tuning process.
    for sigma in sigma_range:
        model = IDBP(args, physics, denoiser)
        for delta in delta_range:
            result = model.test(dataloader, save_dir=None, sigma=sigma, max_iter=args.idbp_max_iter_ft,
                                delta=delta, delta_step=args.idbp_delta_step, verbose=False, plot_results=False)
            
            if result["eval_psnr"] > best_PSNR and result["eval_ssim"]>best_SSIM:
                best_PSNR = result["eval_psnr"]
                best_SSIM = result["eval_ssim"]
                best_delta = delta
                best_sigma = sigma
    
    print('Best delta ', best_delta, ' Best sigma ', best_sigma , ' PSNR: ', best_PSNR, ' and SSIM: ', best_SSIM)
    return {'best_delta':best_delta, 'best_sigma':best_sigma}

def find_best_epsilon(args, kernel, physics, dataloader, denoiser, delta):
    # As proposed, for the specific case of Deblurring, we need to fine-tune the auto-tune parameter epsilon instead for fixed delta
    if args.operation != "Deblurring":
        raise ValueError("This method can only be used for Deblurring task!")
    
    sigma_range = np.arange(0.01, 0.1, 0.01)
    epsilon_range = np.arange(*args.epsilon_range)
    best_PSNR = -99
    best_SSIM = -1

    best_epsilon = -1
    best_sigma=-1

    model = Autotuned_IDBP(args, h=kernel, denoiser=denoiser, physics=physics, delta=delta)
    for sigma in sigma_range:
        for epsilon in epsilon_range:
            result = model.test(dataloader, save_dir=None, num_it=args.idbp_max_iter_ft, eps = epsilon, delta_eps = 1e-4, t = 3, sigma=sigma)
            
            if result["eval_psnr"] > best_PSNR and result["eval_ssim"]>best_SSIM:
                best_PSNR = result["eval_psnr"]
                best_SSIM = result["eval_ssim"]
                best_epsilon = epsilon
                best_sigma=sigma
    
    print('Best epsilon ', best_epsilon , 'and Best sigma:', best_sigma, ' PSNR: ', best_PSNR, ' and SSIM: ', best_SSIM)
    return {'best_epsilon': best_epsilon, 'best_sigma':best_sigma} 
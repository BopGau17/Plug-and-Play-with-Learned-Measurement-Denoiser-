import torch
import deepinv as dinv
import os
import gc
from pathlib import Path
#import wandb

# From my repo
from utils.gen_utils import make_output_dir, save_json
from data.data import build_base_data, build_data_measurement
from .build_models import build_final_model
from .trainer import Trainer_p2
from data.load_CT_datasets import compute_noise_range

def run_phase2(args):
    out_dir = make_output_dir(args.out_dir, "phase2")
    save_json(vars(args), os.path.join(out_dir, "config.json"))

    data = build_data_measurement(args, "phase2")

    if args.operation in ["Deblurring", "Superresolution", "CT", "Inpainting"]:
        channels = args.n_channels
    elif args.operation == "CodedDiffraction":
        channels = args.J
    elif args.operation == "Ptychography":
        channels = 1


    model = build_final_model(args, channels = channels).to(args.device)

    if args.warmup_phase1:
        # Load all the checkpoints and then we should automitically load the LATEST best_ckpt from phase 1 
        ckpt_root = args.out_dir/ "phase1"/ args.operation / "ckpts"

        best_ckpts = list(ckpt_root.glob("*/ckp_best.pth.tar"))
        ckpt_file = max(best_ckpts, key=lambda p: p.stat().st_mtime)
        state_p1 = torch.load(ckpt_file, map_location=args.device, weights_only=True) 
        model.student_grad.model.load_state_dict(state_p1["state_dict"])

        del state_p1
        gc.collect()
        torch.cuda.empty_cache()

    if args.warmup_phase2:
        # Load all the checkpoints and then we should automitically load the LATEST best_ckpt from phase 2 
        ckpt_root = args.out_dir/ "phase2" / args.dataset_name / args.operation / "ckpts"
        best_ckpts = list(ckpt_root.glob("*/ckp_best.pth.tar"))
        ckpt_file = max(best_ckpts, key=lambda p: p.stat().st_mtime)
        state_p2 = torch.load(ckpt_file, map_location=args.device, weights_only=True)
        model.load_state_dict(state_p2["state_dict"])

        del state_p2
        gc.collect()
        torch.cuda.empty_cache()

    weight_decay = args.weight_decay_p2

    optimizer = torch.optim.Adam(model.student_grad.parameters(), lr = args.lr_p2, weight_decay= weight_decay) # Regularization included
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = args.epoch_step_p2, gamma = args.gamma_p2)
    
    ckpt_dir = Path(out_dir)/ args.dataset_name / args.operation / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    
    if args.operation not in ["Deblurring", "Superresolution", "Inpainting"]:
        noise_scaling = compute_noise_range(data["train_dataloader"].dataset, num_samples=len(data["train_dataloader"].dataset),
                                             min_frac=args.min_noise, max_frac=args.max_noise, step_frac=args.noise_step)
        min_noise = noise_scaling['min_noise']
        max_noise = noise_scaling['max_noise']
        noise_step = noise_scaling['noise_step']
        max_pixel = noise_scaling['signal_max']
        if args.operation == "Ptychography":
            losses = dinv.loss.SupLoss(metric = dinv.metric.NMSE())
            metric = dinv.metric.PSNR(max_pixel=None) # The PSNR must be calculated based on largest pixel value instead...
        else:
            losses = dinv.loss.SupLoss(metric = dinv.metric.NMSE())
            metric = dinv.metric.PSNR(max_pixel=None) # For the CDP task, we can try using SNR as an evaluation metric instead of PSNR 
    else:
        min_noise = args.min_noise
        max_noise = args.max_noise
        noise_step = args.noise_step
        max_pixel = 1.0
        losses = dinv.loss.SupLoss(metric = dinv.metric.MSE())
        metric = dinv.metric.PSNR()


    trainer_p2 = Trainer_p2(
    model = model,
    device = args.device,
    save_path = ckpt_dir,
    verbose = True,
    losses = losses,
    physics = dinv.physics.ZeroNoise(),  # Simply a Placeholder
    epochs = args.epoch_p2,
    scheduler = scheduler,
    optimizer = optimizer,
    show_progress_bar = False,
    train_dataloader = data["train_dataloader"], # (Ax, y)
    eval_dataloader = data["val_dataloader"],
    plot_images = False, ## really heavy...
    online_measurements = False, # Set as this first
    compare_no_learning = False, # Turned off no learning due to memory issue 
    #no_learning_method = "y",
    metrics = metric,
    ckp_interval = 300,
    min_noise = min_noise,
    max_noise = max_noise, # Going over 0.055 seems to make the training phase spiral instead of converging.
    noise_step = noise_step, 
    max_pixel=max_pixel,
    use_bias=args.use_bias)

    trainer_p2.train()

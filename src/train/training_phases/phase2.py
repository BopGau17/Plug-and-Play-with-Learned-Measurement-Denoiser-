import torch
import deepinv as dinv
import os
import gc
from pathlib import Path

from src.utils.gen_utils import make_output_dir, save_json
from src.data.data import build_base_data, build_data_measurement, compute_noise_range
from src.models.build_models import build_final_model
from src,train.trainer import Trainer_p2

def run_phase2(cfg):
    out_dir = make_output_dir(cfg.paths.out_dir, "phase2")
    save_json(vars(cfg), os.path.join(out_dir, "config.json"))

    data = build_data_measurement(cfg, "phase2")

    if cfg.experiments.operation in ["Deblurring", "Superresolution", "CT", "Inpainting"]:
        channels = cfg.datasets.n_channels
    elif cfg.experiments.operation == "CodedDiffraction":
        channels = cfg.datasets.J
    elif cfg.experiments.operation == "Ptychography":
        channels = 1


    model = build_final_model(cfg, channels = channels).to(cfg.execution.device)

    if cfg.training.warmup_phase1:
        # Load all the checkpoints and then we should automitically load the LATEST best_ckpt from phase 1 
        ckpt_root = cfg.paths.out_dir/ "phase1"/ cfg.experiments.operation / "ckpts"

        best_ckpts = list(ckpt_root.glob("*/ckp_best.pth.tar"))
        ckpt_file = max(best_ckpts, key=lambda p: p.stat().st_mtime)
        if not best_ckpts:
            raise FileNotFoundError(f"No phase 1 checkpoints found in {ckpt_root}")


        state_p1 = torch.load(ckpt_file, map_location=cfg.execution.device, weights_only=True) 
        model.student_grad.model.load_state_dict(state_p1["state_dict"])

        del state_p1
        gc.collect()
        torch.cuda.empty_cache()

    if cfg.training.warmup_phase2:
        # This is intended for users with limited computational resources, and they want to load the best checkpoint from phase 2 to continue training.
        ckpt_root = cfg.paths.out_dir/ "phase2" / cfg.datasets.dataset_name / cfg.experiments.operation / "ckpts"
        best_ckpts = list(ckpt_root.glob("*/ckp_best.pth.tar"))
        ckpt_file = max(best_ckpts, key=lambda p: p.stat().st_mtime)
        if not best_ckpts:
            raise FileNotFoundError(f"No phase 2 checkpoints found in {ckpt_root}")

        state_p2 = torch.load(ckpt_file, map_location=cfg.execution.device, weights_only=True)
        model.load_state_dict(state_p2["state_dict"])

        del state_p2
        gc.collect()
        torch.cuda.empty_cache()

    weight_decay = cfg.training.weight_decay_p2

    optimizer = torch.optim.Adam(model.student_grad.parameters(), lr = cfg.training.lr_p2, weight_decay= weight_decay) # Regularization included
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = cfg.training.epoch_step_p2, gamma = cfg.training.gamma_p2)
    
    ckpt_dir = Path(out_dir)/ cfg.datasets.dataset_name / cfg.experiments.operation / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    
    if cfg.experiments.operation not in ["Deblurring", "Superresolution", "Inpainting"]:
        noise_scaling = compute_noise_range(data["train_dataloader"].dataset, num_samples=len(data["train_dataloader"].dataset),
                                             min_frac=cfg.training.min_noise, max_frac=cfg.training.max_noise, step_frac=cfg.training.noise_step)
        min_noise = noise_scaling['min_noise']
        max_noise = noise_scaling['max_noise']
        noise_step = noise_scaling['noise_step']
        max_pixel = noise_scaling['signal_max']
        if cfg.experiments.operation == "Ptychography":
            losses = dinv.loss.SupLoss(metric = dinv.metric.NMSE())
            metric = dinv.metric.PSNR(max_pixel=None) 
        else:
            losses = dinv.loss.SupLoss(metric = dinv.metric.NMSE())
            metric = dinv.metric.PSNR(max_pixel=None) 
    else:
        min_noise = cfg.training.min_noise
        max_noise = cfg.training.max_noise
        noise_step = cfg.training.noise_step
        max_pixel = 1.0
        losses = dinv.loss.SupLoss(metric = dinv.metric.MSE())
        metric = dinv.metric.PSNR()


    trainer_p2 = Trainer_p2(
    model = model,
    device = cfg.execution.device,
    save_path = ckpt_dir,
    verbose = True,
    losses = losses,
    physics = dinv.physics.ZeroNoise(),  # Simply a Placeholder
    epochs = cfg.training.epoch_p2,
    scheduler = scheduler,
    optimizer = optimizer,
    show_progress_bar = False,
    train_dataloader = data["train_dataloader"], # (Ax, y)
    eval_dataloader = data["val_dataloader"],
    plot_images = False, 
    online_measurements = False, 
    compare_no_learning = False, 
    metrics = metric,
    ckp_interval = 300,
    min_noise = min_noise,
    max_noise = max_noise, 
    noise_step = noise_step, 
    max_pixel=max_pixel,
    use_bias=cfg.training.use_bias)

    trainer_p2.train()

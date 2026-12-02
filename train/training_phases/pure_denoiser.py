import torch
import deepinv as dinv
import os
import gc
from pathlib import Path

from utils.gen_utils import make_output_dir, save_json
from data.data import build_data_measurement
from .build_models import build_final_model, build_model_phase1
from .trainer import GaussianDRUNetTrainer

def run_denoising(args):
    out_dir = make_output_dir(args.out_dir, "training_runs")
    save_json(vars(args), os.path.join(out_dir, "config.json"))

    # Assuming we don't have ground-truth, we use the data from phase 2, i.e. of pairs (Ax, y)
    measurement_dir = ( 
            args.base_dir / "measurements"/ "pure_denoise" / args.dataset_name / args.operation / f"train{args.img_size}_test{args.img_size_test}" 
            )
    data = build_data_measurement(args, "phase2", save_dir=measurement_dir)
    model = dinv.models.DRUNet(in_channels = args.n_channels,
                        out_channels = args.n_channels,
                        nc = (32, 64, 128, 256),
                        nb = args.nb,  
                        device = args.device,
                        pretrained = None)

    # To avoid complexity, we reuse the parameters naming logics from phase 2, which can also be altered.
    weight_decay = args.weight_decay_p2
    optimizer = torch.optim.Adam(model.parameters(), lr = args.lr_p2, weight_decay= weight_decay) # Regularization included
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = args.epoch_step_p2, gamma = args.gamma_p2)
    
    ckpt_dir = Path(out_dir)/ "pure_denoising" / args.operation / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    if args.operation=="CodedDiffraction":
        metric = dinv.metric.SNR() 
        losses = dinv.loss.SupLoss(metric = dinv.metric.MSE())
    else:
        metric = dinv.metric.PSNR(max_pixel=1.0)
        losses = dinv.loss.SupLoss(metric = dinv.metric.MSE())

    trainer = GaussianDRUNetTrainer(
    args = args,    
    model = model,
    device = args.device,
    save_path = ckpt_dir,
    verbose = True,
    losses = losses,
    metrics = metric,
    physics = dinv.physics.ZeroNoise(), 
    epochs = args.epoch_p2,
    scheduler = scheduler,
    optimizer = optimizer,
    show_progress_bar = False,
    train_dataloader = data["train_dataloader"], # (Ax, y)
    eval_dataloader = data["val_dataloader"],
    plot_images = False,
    online_measurements = False,
    compare_no_learning = True,
    no_learning_method = "y",
    ckp_interval = 300,
    grad_clip=1.0)

    trainer.train()

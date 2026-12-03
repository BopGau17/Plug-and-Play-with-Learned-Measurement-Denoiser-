import torch
import deepinv as dinv
import os
import gc
from pathlib import Path

from src.train.trainer import Reg_Trainer
from src.utils.gen_utils import make_output_dir, save_json
from src.data.data import build_base_data, build_data_measurement
from src.models.build_models import build_final_model
from src.train.losses.JacobianLoss import JacobianLoss

def run_phase3(cfg):
    out_dir = make_output_dir(cfg.paths.out_dir, "phase3")
    save_json(vars(cfg), os.path.join(out_dir, "config.json"))

    data = build_data_measurement(cfg, "phase3")
    model = build_final_model(cfg, channels = cfg.datasets.n_channels).to(cfg.execution.device)
    weight_decay = cfg.training.weight_decay_p3


    if cfg.training.warmup_phase2:
        ckpt_root = cfg.paths.out_dir/ "phase2" / cfg.datasets.dataset_name / cfg.experiments.operation / "ckpts"
        best_ckpts = list(ckpt_root.glob("*/ckp_best.pth.tar"))
        ckpt_file = max(best_ckpts, key=lambda p: p.stat().st_mtime)
        state_p2 = torch.load(ckpt_file, map_location=cfg.execution.device, weights_only=True)
        model.load_state_dict(state_p2["state_dict"])
    
        del state_p2
        gc.collect()
        torch.cuda.empty_cache()    

    optimizer = torch.optim.Adam(model.student_grad.parameters(), lr = cfg.training.lr_p3, weight_decay= weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = cfg.training.epoch_step_p3, gamma = cfg.training.gamma_p3)
    ckpt_dir = Path(out_dir)/ cfg.experiments.operation / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    losses = [dinv.loss.SupLoss(metric = dinv.metric.MSE()),
            JacobianLoss(num_subit = cfg.training.num_subit_p3, mu = cfg.training.mu_p3, eps_tol = cfg.training.eps_tol_p3, tol = cfg.training.tol_p3)]


    trainer_p3 = Reg_Trainer(
    model = model,
    device = cfg.execution.device,
    save_path = ckpt_dir,
    verbose = True,
    losses = losses,
    physics = dinv.physics.ZeroNoise(),  
    epochs = cfg.training.epoch_p3,
    scheduler = scheduler,
    optimizer = optimizer,
    show_progress_bar = False,
    train_dataloader = data["train_dataloader"], # (Ax, y)
    eval_dataloader = data["val_dataloader"],
    plot_images = False,
    online_measurements = False, 
    compare_no_learning = True,
    no_learning_method = "y",
    ckp_interval = 1,
    min_noise = cfg.training.min_noise,
    max_noise = cfg.training.max_noise,
    noise_step = cfg.training.noise_step)

    trainer_p3.train()

    ckpt_root = Path(out_dir) / cfg.experiments.operation / "ckpts"
    run_dir = [p for p in ckpt_root.iterdir() if p.is_dir()]
    latest_ckpt = max(run_dir, key=lambda p: p.stat().st_mtime)

    # Load best model for scaling factor 1.0
    best_model_p3, R_loss = trainer_p3.load_best_model(latest_ckpt, jac_norm=1., alpha =1.0, 
                                                       val_dataloader= data["val_dataloader"], 
                                                       n_images_val = cfg.datasets.n_val_images,
                                                       verbose = True)
    
    # Load best model for scaling factor t
    best_model_p3_scaled, R_loss_scaled = trainer_p3.load_best_model(latest_ckpt,
                                                                 jac_norm = 1.,
                                                                 alpha = cfg.training.alpha_p3,
                                                                 val_dataloader = data["val_dataloader"],
                                                                 n_images_val = cfg.datasets.n_val_images,
                                                                 verbose = True,
                                                                 jac_norm_tensor = R_loss)
    
    # Save the best models and the R_loss values to use it later for eval
    phase3_save_dir = Path(out_dir) / cfg.experiments.operation / "best_models"
    phase3_save_dir.mkdir(parents=True, exist_ok=True) 
    
    torch.save({
        "best_model_p3": best_model_p3.state_dict(), #state_dict for non_scaled model
        "best_model_p3_scaled": best_model_p3_scaled.state_dict(), #state_dict for scaled model
        "R_loss": R_loss,
        "R_loss_scaled": R_loss_scaled
    }, phase3_save_dir / "best_models.pth.tar")    

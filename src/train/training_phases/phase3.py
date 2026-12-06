import torch
import deepinv as dinv
import os
import gc
from pathlib import Path
from omegaconf import OmegaConf


from src.train.trainer import Reg_Trainer
from src.utils.gen_utils import make_output_dir, save_json
from src.data.data import build_base_data, build_data_measurement
from src.models.build_models import build_final_model
from src.train.losses.JacobianLoss import JacobianLoss

def _get_model_channels(cfg):
    operation = str(cfg.experiments.operation).replace(" ", "").lower()

    if operation in {"Deblurring", "Superresolution", "CT"}:
        return int(cfg.datasets.n_channels)
    if operation == "CodedDiffraction":
        return int(cfg.datasets.J)

    raise ValueError(
        f"Unsupported operation for phase 3: {cfg.experiments.operation!r}."
    )

def format_mu_name(mu):
    return f"{float(mu):.0e}".replace("e-0", "e-").replace("e+0", "e+")

def _load_latest_phase2_checkpoint(checkpoint_root, device):
    checkpoint_root = Path(checkpoint_root)
    if not checkpoint_root.is_dir():
        raise FileNotFoundError(
            f"Phase-2 checkpoint directory does not exist: {checkpoint_root}"
        )

    checkpoints = list(checkpoint_root.glob("*/ckp_best.pth.tar"))
    if not checkpoints:
        raise FileNotFoundError(
            f"No best phase-2 checkpoint (*/ckp_best.pth.tar) found in "
            f"{checkpoint_root}. Train phase 2 first or set warmup_phase2: false."
        )

    latest_checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime)
    return torch.load(latest_checkpoint, map_location=device, weights_only=True)


def _release_checkpoint_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_phase3(cfg):
    output_root = Path(cfg.paths.out_dir).expanduser().resolve()
    out_dir = Path(make_output_dir(str(output_root), "phase3"))
    save_json(OmegaConf.to_container(cfg, resolve=True), str(out_dir / "config.json"))

    data = build_data_measurement(cfg, "phase3")
    model = build_final_model(cfg, channels=_get_model_channels(cfg)).to(
        cfg.execution.device
    )

    if bool(cfg.training.get("warmup_phase2", False)):
        checkpoint_root = (
            output_root
            / "phase2"
            / str(cfg.datasets.dataset_name)
            / str(cfg.experiments.operation)
            / "ckpts"
        )
        checkpoint = _load_latest_phase2_checkpoint(
            checkpoint_root, cfg.execution.device
        )
        if "state_dict" not in checkpoint:
            raise KeyError(
                f"The phase-2 checkpoint in {checkpoint_root} has no 'state_dict' entry."
            )
        model.load_state_dict(checkpoint["state_dict"])
        del checkpoint
        _release_checkpoint_memory()

    # ---- trainer's parameters ----
    weight_decay = cfg.training.weight_decay_p3
    optimizer = torch.optim.Adam(model.student_grad.parameters(), lr = cfg.training.lr_p3, weight_decay= weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = cfg.training.epoch_step_p3, gamma = cfg.training.gamma_p3)
    
    ckpt_dir = out_dir / str(cfg.experiments.operation) / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    mu_nametag = format_mu_name(cfg.training.mu_p3)
    phase3_mu_dir = out_dir / str(cfg.experiments.operation) / f"mu_{mu_nametag}"
    ckpt_dir = phase3_mu_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    min_noise = float(cfg.training.min_noise)
    max_noise = float(cfg.training.max_noise)
    noise_step = float(cfg.training.noise_step)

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
    min_noise = min_noise,
    max_noise = max_noise,
    noise_step = noise_step)

    trainer_p3.train()

    # ---- This step is essential for loading previous epochs for load_best_model
    ckpt_step = int(trainer_p3.ckp_interval)
    ckpt_epochs = list(
        range(
            ckpt_step,
            ckpt_step * (int(trainer_p3.epochs) // ckpt_step),
            ckpt_step
        )
    )

    ckpt_epochs.append(int(trainer_p3.epochs) - 1)
    expected_ckpt_names = {
        f"ckp_{epoch}.pth.tar" for epoch in ckpt_epochs
    } 

    run_directories = []
    for path in ckpt_dir.iterdir():
        if path.is_dir():
            names = {ckp.name for ckp in path.glob("ckp_*.pth.tar")}
            if expected_ckpt_names.issubset(names):
                run_directories.append(path)

    if not run_directories:
        raise FileNotFoundError(
            f"Training completed but no checkpoint run directory was found in {ckpt_dir}."
        )
    latest_run = max(run_directories,
     key=lambda path: max(
            (path / name).stat().st_mtime for name in expected_ckpt_names
        )
     )
     print(f"Loading 3rd Phase epoch checkpoints from: {latest_run}", flush=True)

    # Load best model for scaling factor 1.0
    best_model_p3, R_loss = trainer_p3.load_best_model(
        latest_run, jac_norm=1., alpha =1.0, 
        val_dataloader= data["val_dataloader"], 
        n_images_val = cfg.datasets.n_val_images,
        verbose = True)

    best_model_p3_state = {
        key: value.detach().cpu().clone()
        for key, value in best_model_p3.state_dict.items()
    }   
    jacobian_norm = torch.as_tensor(R_loss).detach().cpu().clone()
    
    # Load best model for scaling factor t
    best_model_p3_scaled, R_loss_scaled = trainer_p3.load_best_model(
        latest_run,
        jac_norm = 1.,
        alpha = cfg.training.alpha_p3,
        val_dataloader = data["val_dataloader"],
        n_images_val = cfg.datasets.n_val_images,
        verbose = True,
        jac_norm_tensor = R_loss)
    
    best_model_p3_scaled_state = {
        key: value.detach().cpu().clone 
        for key, value in best_model_p3_scaled.state_dict().items()
    }
    jacobian_norm_scaled = torch.as_tensor(R_loss_scaled).detach().cpu().clone()
    
    # Save the best models and the R_loss values to use it later for eval
    phase3_save_dir = phase3_mu_dir / "best_models"
    phase3_save_dir.mkdir(parents=True, exist_ok=True) 
    
    final_ckpt = phase3_save_dir / "best_models.pth.tar"

    torch.save({
        "best_model_p3":  best_model_p3_state, #state_dict for non_scaled model
        "best_model_p3_scaled": best_model_p3_scaled_state, #state_dict for scaled model
        "R_loss": jacobian_norm,
        "R_loss_scaled": jacobian_norm_scaled
    }, final_ckpt
)    

print(f"Saved final Phase 3 model(s) to {final_ckpt}", flush=True)
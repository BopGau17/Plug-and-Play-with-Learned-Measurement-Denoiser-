import torch
import deepinv as dinv
import os
import gc
from pathlib import Path

from src.utils.gen_utils import make_output_dir, save_json
from src.data.data import build_base_data, build_data_measurement, compute_noise_range
from src.models.build_models import build_final_model
from src.train.trainer import Trainer_p2

def _get_model_channels(cfg):
    """Return the number of channels expected by the denoiser for this task."""
    operation = str(cfg.experiments.operation).replace(" ", "").lower()

    if operation in {"Deblurring", "Superresolution", "CT"}:
        return int(cfg.datasets.n_channels)
    if operation == "CodedDiffraction":
        return int(cfg.datasets.J)
    if operation == "Ptychography":
        return 1

    raise ValueError(
        f"Unsupported operation for phase 2: {cfg.experiments.operation!r}."
    )

def _load_latest_checkpoint(checkpoint_root, device, phase_name):
    checkpoint_root = Path(checkpoint_root)
    if not checkpoint_root.is_dir():
        raise FileNotFoundError(
            f"{phase_name} checkpoint directory does not exist: {checkpoint_root}"
        )

    checkpoints = list(checkpoint_root.glob("*/ckp_best.pth.tar"))
    if not checkpoints:
        raise FileNotFoundError(
            f"No best {phase_name} checkpoint (*/ckp_best.pth.tar) found in "
            f"{checkpoint_root}. Train that phase first or disable its warm-up."
        )

    latest_checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime)
    return torch.load(latest_checkpoint, map_location=device, weights_only=True)


def _release_checkpoint_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_phase2(cfg):
    output_root = Path(cfg.paths.out_dir).expanduser().resolve()
    out_dir = Path(make_output_dir(str(output_root), "phase2"))
    save_json(OmegaConf.to_container(cfg, resolve=True), str(out_dir / "config.json"))

    data = build_data_measurement(cfg, "phase2")
    channels = _get_model_channels(cfg)
    model = build_final_model(cfg, channels=channels).to(cfg.execution.device)

    if bool(cfg.training.get("warmup_phase1", False)):
        checkpoint_root = output_root / "phase1" / str(cfg.experiments.operation) / "ckpts"
        checkpoint = _load_latest_checkpoint(
            checkpoint_root, cfg.execution.device, "phase 1"
        )
        if "state_dict" not in checkpoint:
            raise KeyError(
                f"The phase-1 checkpoint in {checkpoint_root} has no 'state_dict' entry."
            )
        model.student_grad.model.load_state_dict(checkpoint["state_dict"])
        del checkpoint
        _release_checkpoint_memory()

    if bool(cfg.training.get("warmup_phase2", False)):
        checkpoint_root = (
            output_root
            / "phase2"
            / str(cfg.datasets.dataset_name)
            / str(cfg.experiments.operation)
            / "ckpts"
        )
        checkpoint = _load_latest_checkpoint(
            checkpoint_root, cfg.execution.device, "phase 2"
        )
        if "state_dict" not in checkpoint:
            raise KeyError(
                f"The phase-2 checkpoint in {checkpoint_root} has no 'state_dict' entry."
            )
        model.load_state_dict(checkpoint["state_dict"])
        del checkpoint
        _release_checkpoint_memory()

    # ---- trainer's parameters ----
    weight_decay = cfg.training.weight_decay_p2
    optimizer = torch.optim.Adam(model.student_grad.parameters(), lr = cfg.training.lr_p2, weight_decay= weight_decay) # Regularization included
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = cfg.training.epoch_step_p2, gamma = cfg.training.gamma_p2)
    
    ckpt_dir = out_dir / str(cfg.datasets.dataset_name) / str(cfg.experiments.operation) / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    
    if cfg.experiments.operation not in ["Deblurring", "Superresolution"]:
        noise_scaling = compute_noise_range(data["train_dataloader"].dataset, num_samples=len(data["train_dataloader"].dataset),
                                             min_frac=cfg.training.min_noise, max_frac=cfg.training.max_noise, step_frac=cfg.training.noise_step)
        
        min_noise = float(noise_scaling['min_noise'])
        max_noise = float(noise_scaling['max_noise'])
        noise_step = float(noise_scaling['noise_step'])
        max_pixel = float(noise_scaling['signal_max'])

        losses = dinv.loss.SupLoss(metric = dinv.metric.NMSE())
        metric = dinv.metric.PSNR(max_pixel=None) 

    else:
        min_noise = float(cfg.training.min_noise)
        max_noise = float(cfg.training.max_noise)
        noise_step = float(cfg.training.noise_step)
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
    use_bias=bool(cfg.training.get("use_bias", False))
    )

    trainer_p2.train()

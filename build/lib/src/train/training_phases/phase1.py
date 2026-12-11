import torch
import deepinv as dinv
import os
from pathlib import Path
from omegaconf import OmegaConf

from src.utils.gen_utils import make_output_dir, save_json
from src.data.data import build_base_data, build_data_measurement
from src.models.build_models import build_model_phase1

def run_phase1(cfg):

    operation = cfg.experiments.operation
    if operation == "CodedDiffraction":
        raise NotImplementedError("For CodedDiffraction: phase1 training was intentionally skipped.")

    out_dir = Path(make_output_dir(cfg.paths.out_dir, "phase1"))
    OmegaConf.save(cfg, Path(out_dir) / "config.yaml")
    
    data = build_data_measurement(cfg, "phase1", False)
    model = build_model_phase1(cfg, physics=data['physics'], dataloader=data['train_dataloader']).to(cfg.execution.device)
    
    # ---- Defining parameters for trainer ----
    weight_decay = cfg.training.weight_decay_p1
    optimizer = torch.optim.Adam(model.parameters(), lr = cfg.training.lr_p1, weight_decay= weight_decay) # Regularization included
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = cfg.training.epoch_step_p1, gamma = cfg.training.phase1.gamma)
    
    # ---- Saving directions for the checkpoints ----
    ckpt_dir = Path(out_dir)/ cfg.experiments.operation / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    

    trainer = dinv.Trainer(
    model = model,
    device = cfg.execution.device,
    save_path = str(ckpt_dir),
    verbose = True,
    physics = dinv.physics.ZeroNoise(),  # Simply a Placeholder
    epochs = cfg.training.epoch_p1,
    scheduler = scheduler,
    optimizer = optimizer,
    show_progress_bar = False,
    train_dataloader = data["train_dataloader"], #(Ax - y, y)
    eval_dataloader = data["val_dataloader"],
    online_measurements = False, # Set as this first
    compare_no_learning = True,
    no_learning_method = "y",
    ckp_interval = 5)
    #wandb_setup=wandb_setup)

    trainer.train()
    #wandb.run.finish()

    # save the checkpoint for the warm-up in phase 2
    phase1_ckpt_dir = Path(cfg.paths.out_dir) / operation / "ckpts.pth.tar"
    torch.save(
    {"model_state_dict": model.state_dict()},
    phase1_ckpt_dir
    )


import deepinv as dinv
import torch

#TODO:

def load_phase2_model(cfg, ckpt_path):
    r"""
        This function loads the phase 2 model from checkpoint file path. 
    """
    best_ckpts = list(ckpt_path.glob("ckp_best.pth.tar"))
    if not best_ckpts:
        best_ckpts = list(ckpt_path.glob("*/ckp_best.pth.tar"))

    if not best_ckpts:
        raise FileNotFoundError(
        f"No ckp_best.pth.tar found under {ckpt_path}")

    ckpt_file = max(best_ckpts, key=lambda p: p.stat().st_mtime)

    print(f"Loading checkpoint: {ckpt_file}", flush=True)

    state = torch.load(
    ckpt_file,
    map_location=cfg.execution.device,
    weights_only=True)

    return state


def load_phase3_model(cfg, ckpt_path, scaled=False):
    r"""
        This function loads the phase 3 model from checkpoint file path. Scaled can be set to True to load the scaled version of the model.
        NOTE: Since training in phase 3 consists of training and loading the best model with respect to the relaxation strength, this separate function is required to stay clear to the loading logics.
    """

import os
import json
import random
from datetime import datetime
import numpy as np
import torch

def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def make_output_dir(base_dir: str, phase_name: str) -> str:
    #stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(base_dir, f"{phase_name}")  #_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def save_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)

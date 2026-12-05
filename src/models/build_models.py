import deepinv as dinv
import torch 
from torch import nn

from src.models.MGS import GSPnP


def NoiseLevelEstimator(cfg, physics, dataset):
  r"""
    The most basic estimation of Noise level estimation for LogPoissonNoise. However, this estimation is directly the formula of generating the measurement
    Thus it generaly fails if we don't have the ground-truth, moreover, it might underestimate the true noise level. Thus we should follow a more structure, `blind`-setting of estimation with a Neural Network
    for more complicated variants, see for example: https://arxiv.org/abs/2210.04866
  """
  
  if cfg.noise.noise_mode != "LogPoisson":
    raise ValueError("NoiseLevelEstimator is only defined for LogPoisson Noise type")
  
  device = torch.device(cfg.execution.device)
  N0 = torch.tensor(cfg.noise.N0).to(device)
  mu = torch.tensor(cfg.noise.mu).to(device)

  if len(dataset) == 0:
    raise ValueError("Can NOT estimate noise level from an empty dataset!")

  estimate = []
  physics_for_estimation = physics.to(device)

  for Ax, y in dataset:
    Ax = Ax.to(cfg.execution.device)

    noise_img = cfg.noise.N0*torch.exp(-Ax*cfg.noise.mu)
    res += torch.sqrt(noise_img).mean()

  noise_level = res / len(dataset)
  return noise_level

class DRUNetWrapper(dinv.models.DRUNet):
    """
     A wrapper to allows us to pass the noise_level easier. This class is meant to simplify the first training phase of the model
    """
    def __init__(self,init_sigma, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.init_sigma = init_sigma

    def forward(self, y,physics = None, sigma = None, **kwargs):
        if sigma is None:
            if self.init_sigma is None:
                raise ValueError("DRUNet works in non-blind setting")
            else:
                current_sigma = self.init_sigma
        else:
            current_sigma = sigma
        
        current_sigma = torch.as_tensor(current_sigma, device=y.device, dtype=y.dtype)
        batch_size = y.shape[0]
        sigma_tensor = current_sigma.repeat(batch_size)
 
        return super().forward(y, sigma_tensor)
    
def _phase1_noise_level(cfg, physics, dataset):
    noise_mode = str(cfg.noise.noise_mode)

    if noise_mode in ["Gaussian", "Rician"]:
        return float(cfg.noise.sigma)
    if noise_mode == "Poisson":
        return float(cfg.noise.gain)
    if noise_mode == "ShotNoise":
        raise NotImplementedError(
            "Phase 1 can/was intentionally skipped for CodedDiffraction with ShotNoise setting."
        )
    if noise_mode == "LogPoisson":
        return NoiseLevelEstimator(cfg=cfg, physics=physics, dataset=dataset)

def build_model_phase1(cfg, dataloader=None, physics=None) -> nn.Module:
    if dataloader is None or not hasattr(dataloader, "dataset"):
        raise ValueError("Require training data for estimating intial noise level.")

    noise_level_img = _phase1_noise_level(cfg=cfg, physics=physics, dataset=dataloader.dataset)

    model = DRUNetWrapper(in_channels = cfg.datasets.n_channels,
                        out_channels = cfg.datasets.n_channels,
                        nc = (32, 64, 128, 256),
                        nb = cfg.model.nb,  
                        device = cfg.execution.device,
                        act_mode = 's',  # softplus activation function
                        pretrained = None,
                        init_sigma = noise_level_img) 
    return model


def build_final_model(cfg, channels) -> nn.Module:
    denoiser =dinv.models.DRUNet(in_channels = channels,
                        out_channels = channels,
                        nc = (32, 64, 128, 256),
                        nb = cfg.model.nb,   
                        device = cfg.execution.device,
                        act_mode = 's',  
                        pretrained = None)

    GS = GSPnP(cfg=cfg, denoiser=denoiser, detach = False) #Set detach = False ist needed for training
    return GS

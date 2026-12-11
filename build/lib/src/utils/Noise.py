import torch
import deepinv as dinv

class ShotNoise(dinv.physics.NoiseModel):
  def __init__(self, alpha, *args, **kwargs):
    r"""
      Dont forget the noise is added to the INTENSITY, so alpha input must be squared
    """
    super().__init__(*args, **kwargs)
    self.alpha = alpha 
  
  def forward(self, y):
    r"""
      Return the ShortNoise noisy measurement, this implementation was taken from "https://github.com/alexdenker/PnP-for-Ptychography/blob/main/pnp_ptychography.py#L70$0"
    """
    # NEW: fix ShotNoise implementation here, the Implmementation in the original repo is wrong, it should be added to the INTENSITY, not the amplitude!
    intensity_noise = self.alpha * (y) * torch.randn_like(y)
    y_noisy = y**2 + intensity_noise
    y_noisy[y_noisy < 0] = 0.
    y_noisy = torch.sqrt(y_noisy + 1e-8)
    return y_noisy


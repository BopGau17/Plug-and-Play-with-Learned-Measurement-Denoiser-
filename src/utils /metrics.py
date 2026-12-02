import deepinv as dinv
import torch

class LPIPS(dinv.metric.LPIPS):
  r"""
    This is a helper metric that calculate the LPIPS score for gray-scaled images by replicating it into three (identical) channels. Current backbones of LPIPS are only trained for color images (3 channels)
  """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def forward(self, x_net, x, **kwargs):
        # Ensure the inputs are clamped in the valid range [0, 1]
        x_net = torch.clamp(x_net, 0, 1)
        x = torch.clamp(x, 0, 1)

        # Handle unbatched tensors (C, H, W) by adding a batch dimension
        is_unbatched = x_net.ndim == 3
        if is_unbatched:
            x_net = x_net.unsqueeze(0)
            x = x.unsqueeze(0)

        # If the input is grayscale, convert it to 3 channels by repeating
        if x_net.shape[1] == 1:
            x_net = x_net.repeat(1, 3, 1, 1)
            x = x.repeat(1, 3, 1, 1)
        
        # Compute LPIPS distance via the parent class
        return super().forward(x_net, x)

class PSNR_P(dinv.metric.Metric):
  r"""
    This metric compute the PSNR for the phase based on the paper https://arxiv.org/pdf/2412.02548$0.
    For the definition, see: https://github.com/alexdenker/PnP-for-Ptychography/blob/main/src/utils.py#L328$0
  """
  def __init__(self):
    super().__init__()
    self.name = "PSNR_P"

  def _align_global_phase(self, x, xt):
    r"""
      correct the global phase before computing the PSNR 
      note that this was actually taken by reading: https://deepinv.github.io/deepinv/api/stubs/deepinv.optim.phase_retrieval.correct_global_phase.html#deepinv.optim.phase_retrieval.correct_global_phase$0
    """
    # complex scalar per batch/item
    inner = torch.sum(xt.conj() * x, dim=(-2, -1), keepdim=True)
    theta = torch.angle(inner)
    return x * torch.exp(-1j * theta)

  def MSE(self, x, xt):
    x = self._align_global_phase(x, xt)
    x_phase = torch.angle(x)
    xt_phase = torch.angle(xt)
    #diff = xt_phase - x_phase + torch.pi
    diff = (xt_phase - x_phase + torch.pi) % (2 * torch.pi) - torch.pi

    return torch.sum(diff ** 2) / (x.shape[-1] * x.shape[-2])

  def forward(self, x, xt):
    MSE = self.MSE(x, xt)

    output = 10*torch.log10((2*torch.pi)**2 / MSE)
    return output

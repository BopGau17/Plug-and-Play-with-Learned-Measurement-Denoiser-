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

import deepinv as dinv
import torch

class Subsampling(torch.nn.Module):
    def __init__(self, num_subsample, device=None, *args, **kwargs):
        super().__init__()
        self.num_subsample = num_subsample

    def forward(self, y):
        num_angles = y.shape[-2]  # deepinv Tomography output: (B, C, A, W)
        assert self.num_subsample <= num_angles, (
            f"num_subsample ({self.num_subsample}) must be <= num_angles ({num_angles})"
        )
        start = torch.randint(0, num_angles - self.num_subsample + 1, (1,)).item()
        return y[..., start:start + self.num_subsample, :]


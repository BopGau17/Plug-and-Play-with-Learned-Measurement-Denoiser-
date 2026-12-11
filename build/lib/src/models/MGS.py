import deepinv as dinv
from torch import nn
import torch

class StudentGrad(nn.Module):
    def __init__(self, denoiser):
        super().__init__()
        self.model = denoiser

    def forward(self, x, sigma):
        return self.model(x, sigma)

class GSPnP(dinv.models.Denoiser):
    r"""
    This implementation is an adaptation of the Gradient-step denoiser (Huralt el al.: https://arxiv.org/abs/2110.03220v2).
    For the original implementation, see: 'https://github.com/deepinv/deepinv/blob/main/deepinv/models/GSPnP.py'

    :param torch.nn.Module denoiser: Denoiser model.
    :param float alpha: Scaling parameter, this might be interesting only at the final training phase (with regularization), but should not be overlooked
    :param bool detach: If `True`, the denoiser output will be detached from the computation graph.
        Setting this to `False` allows one to compute the gradient of the denoiser output with respect to the input, it is necessary in training.
        Default is `True`.
    """

    def __init__(self, cfg, denoiser, alpha: float = 1.0, eps: float = .01, lip: float = .99, detach: bool = True):
        super().__init__()
        self.student_grad = StudentGrad(denoiser)
        self.alpha = alpha
        self.detach = detach
        self.img_size = cfg.datasets.img_size
        self.device = cfg.execution.device
        self.eig_vec = torch.randn([1,cfg.datasets.n_channels, cfg.datasets.img_size, cfg.datasets.img_size]).to(cfg.execution.device)
        self.eps = eps
        self.lip = lip

    def potential(
        self, x: torch.Tensor,sigma: float | torch.Tensor, y_m: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        N = self.student_grad(x, sigma)

        return (
            0.5
            * self.alpha
            * torch.linalg.vector_norm(x - N - y_m, dim=tuple(range(1, x.dim())), ord=2) ** 2 
            )

    def potential_grad(
        self, x: torch.Tensor, sigma: float | torch.Tensor, y_m: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        r"""
        Calculate :`\nabla g` the gradient of the regularizer `g` at input `x`.

        :param torch.Tensor x: Input image
        :param float sigma: Denoiser level`\sigma` (std)
        """

        with torch.enable_grad():
            x_diff = x.detach().requires_grad_(True)
            N = self.student_grad(x_diff, sigma)
            JN = torch.autograd.grad(
                N, x_diff, grad_outputs= x - N - y_m, 
                create_graph= True,
                retain_graph = True)[0]
        if self.detach:
            x = x.detach()
            JN = JN.detach()

        Dg = x - N - y_m - JN
        return self.alpha * Dg

    def forward(self, x: torch.Tensor, sigma: float | torch.Tensor, y_m: torch.Tensor) -> torch.Tensor:
      r"""
    Denoising with Gradient Step Denoiser

    :param torch.Tensor x: Current iterate
    :param torch.Tensor y_m: Noisy observation
    :param float sigma: Denoiser level (std)
    """
      Dg = self.potential_grad(x = x, sigma = sigma, y_m = y_m)
      eps = self.eps
      L =self.lip
      x_hat = (1-eps*(1-L))*x - Dg  
      return x_hat

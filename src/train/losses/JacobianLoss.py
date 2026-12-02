import deepinv as dinv
import torch

class JacobianLoss(dinv.loss.Loss):
    """
    A simplified version of the Jacobian loss through Power iteration
    rewritten based on the script provided by Dr. Oleh Melnyk (TU Berlin) and Dr. Sebastian Neumayer (TU Chemnitz) to guarantee the Gradient flows correctly
    """
    def __init__(self, num_subit, mu, eps_tol, tol, **kwargs):
        super().__init__()
        self.num_subit = num_subit
        self.mu = mu   
        self.eps_tol = eps_tol 
        self.tol = tol

    def hessian_vector_product(self, x, v, y_m, sigma, model, physics, diff=False):
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            N = model.student_grad(x, sigma)
            JN = torch.autograd.grad(
                N, x, grad_outputs=x - N - y_m, create_graph=True
            )[0]

            grad = x - N - y_m - JN
            dot = (grad * v).sum()
            hvp = torch.autograd.grad(dot, x, create_graph=diff)[0]
        if diff:
            return hvp
        return hvp.detach()

    def raw_jacobian_norm(self,
        x_net: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        sigma: torch.Tensor | float,
        physics: dinv.physics.Physics,
        model: torch.nn.Module,
        z: torch.Tensor = None, 
        **kwargs,
    ) -> torch.Tensor:

        hvp = torch.rand(x.shape, device=x.device, dtype=x.dtype) * 2 - 1
        hvp_old = hvp.clone()
        if z is not None:
            w = z.detach()
        else:
            bal = torch.rand(x.size(0), device=x.device, dtype=x.dtype).view(-1, 1, 1, 1)
            w = x.detach() * bal + y.detach() * (1 - bal)
            
        w = w.requires_grad_(True)

        for i in range(self.num_subit):
            hvp = self.hessian_vector_product(x=w, v=hvp, y_m=y, sigma=sigma, model=model, physics=physics, diff=False).detach()
            norms = torch.linalg.vector_norm(hvp, dim=(1, 2, 3), keepdim=True)
            hvp = hvp / (norms + 1e-8)
            
            if torch.norm(hvp - hvp_old) / x.size(0) < self.tol:
                break
            hvp_old.copy_(hvp)

        hvp = hvp.clone(memory_format=torch.contiguous_format).detach()
        hvp = self.hessian_vector_product(x=w, v=hvp, y_m=y, sigma=sigma, model=model, physics=physics, diff=True)

        spectral_norm = torch.sqrt(torch.sum(hvp ** 2, dim=[1, 2, 3]))
        return spectral_norm
    
    def forward(self, x_net, x, y, sigma, physics, model, z=None, **kwargs):
        if self.mu == 0:
            return torch.tensor(0.0, device=x.device, requires_grad=model.training)

        spectral_norm = self.raw_jacobian_norm(x_net, x, y, sigma, physics, model, z=z)
        norm_penalty = torch.nn.functional.relu(spectral_norm - (1 - self.eps_tol))
        norm_loss = torch.sum(norm_penalty) / x.size(0)
        
        return self.mu * norm_loss

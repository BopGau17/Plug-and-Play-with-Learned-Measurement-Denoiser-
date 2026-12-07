import torch
import deepinv as dinv

from src.utils.metrics import LPIPS

# NOTE: This implementation is based on the theory derived in "Total Variation Based Rician Denoising and Deblurring Model" (Pascal Getreuer, Melissa Tong and Luminita Vese): https://ww3.math.ucla.edu/camreport/cam11-67.pdf

TV_prior = dinv.optim.TVPrior(n_it_max =100)
nabla, nabla_adjoint = TV_prior.nabla, TV_prior.nabla_adjoint
CBAR = 0.8246
a1, a2, a3, a4, a5 = .950037, 2.38944, 1.48937, 2.57541, 4.65314

# Import the metrics
p_loss = dinv.metric.PSNR()
m_loss = dinv.metric.SSIM()


def Bessel_ratio(t):      
    return (t**3 + a1*t**2 + a2*t) / (t**3 + a3*t**2 + a4*t + a5)

def Bessel_ratio_prime(t):
    num = (a3-a1)*t**4 + 2*(a4-a2)*t**3 + (3*a5-a2*a3+a1*a4)*t**2 + 2*a1*a5*t + a2*a5
    return num / (t**3 + a3*t**2 + a4*t + a5)**2

def dG(z, f, sigma):     
    z = torch.clamp_min(z, CBAR*sigma)
    return z/sigma**2 - f/sigma**2 * Bessel_ratio(f*z/sigma**2)

def prox_z(yc, f, sigma, gamma, iters=30):
    """argmin_{z>=0} G~_sigma(z; f) + gamma/2 (z - yc)^2, elementwise."""
    c  = CBAR*sigma
    sl = dG(torch.full_like(f, c), f, sigma)             
    case1 = sl + gamma*(c - yc) >= 0
    z1 = torch.clamp_min(yc - sl/gamma, 0.0)           

    phi  = lambda z: (1/sigma**2 + gamma)*z - f/sigma**2*Bessel_ratio(f*z/sigma**2) - gamma*yc
    dphi = lambda z: (1/sigma**2 + gamma) - f**2/sigma**4*Bessel_ratio_prime(f*z/sigma**2)
    lo = torch.full_like(yc, c)
    hi = torch.clamp_min((f/sigma**2 + gamma*yc)/(1/sigma**2 + gamma), c) + 1e-12
    z  = torch.minimum(torch.maximum(yc, lo), hi)
    for _ in range(iters):                             
        p   = phi(z)
        neg = p < 0
        lo  = torch.where(neg, z, lo)
        hi  = torch.where(neg, hi, z)
        zn  = z - p/dphi(z)
        z   = torch.where((zn > lo) & (zn < hi), zn, 0.5*(lo + hi))
    return torch.where(case1, z1, z)

def cg(A, b, x0, max_iter=20, tol=1e-5):
    """Solve A x = b for SPD A (callable). Tensors (B,C,D,H,W); per-sample dot products."""
    dot = lambda a, c: (a * c).flatten(1).sum(1).view(-1, *([1] * (a.ndim - 1)))
    x = x0.clone()
    r = b - A(x)
    p = r.clone()
    rs = dot(r, r)
    bnorm2 = dot(b, b).clamp_min(1e-30)
    for _ in range(max_iter):
        if (rs <= (tol**2) * bnorm2).all():
            break
        Ap = A(p)
        alpha = rs / dot(p, Ap).clamp_min(1e-30)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = dot(r, r)
        p = r + (rs_new / rs.clamp_min(1e-30)) * p
        rs = rs_new
    return x

def RicianTV(y, physics, sigma, lam, gamma_1, gamma_2, max_iter, num_subit,
             tol=None, x_init = None):
    alpha = 1.0/lam
    ratio = gamma_2/gamma_1
    F  = physics.A
    Ft = physics.A_adjoint
    x = x_init.clone()

    b1 = torch.zeros_like(nabla(x)); d = b1.clone()
    z  = F(x); b2 = torch.zeros_like(z)

    lhs = lambda u: ratio*Ft(F(u)) + nabla_adjoint(nabla(u))

    for ik in range(max_iter):
        x_old = x.clone()
        v  = nabla(x) + b1
        nv = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        d  = v / nv.clamp_min(1e-12) * torch.relu(nv - alpha/gamma_1)

        # ---- z-subproblem (per voxel); y is the measurement f ----
        z = prox_z(F(x) + b2, y, sigma, gamma_2)

        # ---- u-subproblem ----
        rhs = ratio*Ft(z - b2) + nabla_adjoint(d - b1)
        x = cg(lhs, rhs, x0=x, max_iter=num_subit, tol=1e-5)

        # ---- Bregman updates ----
        b1 = b1 + nabla(x) - d
        b2 = b2 + F(x) - z

        if tol is not None and (x - x_old).norm() / (x_old.norm() + 1e-6) < tol:
            print(f"Early stopped at iteration {ik}")
            break
    return x

def find_best_param_rician(alpha_range, max_iter, num_subit, val_dataloader, physics, device):
    best_alpha = -1

    lpips = LPIPS(net_type='alex', device=device)
    best_psnr = -99
    best_ssim = -1
    best_lpips = -99

    physics = physics.to(device)

    for alpha in alpha_range:
        for batch_idx, batch in enumerate(val_dataloader):
            x_batch, y_batch = batch
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            x_init = physics.fbp(y_batch) 
            
            x_rec = RicianTV(y_batch, physics, sigma=physics.noise_model.sigma, lam=alpha, gamma_1=2.0, gamma_2=2.0,
                             max_iter=max_iter, num_subit=num_subit, tol=1e-5, x_init=x_init)

            psnr_val = p_loss(x_rec, x_batch)
            ssim_val = m_loss(x_rec, x_batch)
            lpips_val = lpips(x_rec, x_batch)

            if psnr_val > best_psnr:
                best_psnr = psnr_val
                best_ssim = ssim_val
                best_lpips = lpips_val
                best_alpha = alpha

    print("Best alpha: ", best_alpha, 'with PSNR: ', best_psnr, ' SSIM: ', best_ssim, ' LPIPS: ', best_lpips)
    return {"best_alpha": best_alpha, "best_psnr": best_psnr, "best_ssim": best_ssim, "best_lpips": best_lpips}

def best_alpha_eval(alpha, max_iter, num_subit, test_dataloader, physics, device):
    psnr_all = []   
    ssim_all = []
    lpips_all = []

    physics = physics.to(device)
    lpips = LPIPS(net_type='alex', device=device)

    for batch_idx, batch in enumerate(test_dataloader):
        x_batch, y_batch = batch
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        x_init = physics.fbp(y_batch) 

        # NOTE: based on the experiments and the theory derived in the paper, the exact noise level is provided. This makes the comparison, however, quite unfair. 
        x_rec = RicianTV(y_batch, physics, sigma=physics.noise_model.sigma, lam=alpha, gamma_1=2.0, gamma_2=2.0,
                         max_iter=max_iter, num_subit=num_subit, tol=1e-5, x_init=x_init)

        psnr_val = p_loss(x_rec, x_batch)
        ssim_val = m_loss(x_rec, x_batch)
        lpips_val = lpips(x_rec, x_batch)

        psnr_all.append(psnr_val.item())
        ssim_all.append(ssim_val.item())
        lpips_all.append(lpips_val.item())
    
    psnr_mean = torch.tensor(psnr_all).mean().item()
    ssim_mean = torch.tensor(ssim_all).mean().item()
    lpips_mean = torch.tensor(lpips_all).mean().item()

    psnr_std = torch.tensor(psnr_all).std().item()
    ssim_std = torch.tensor(ssim_all).std().item()
    lpips_std = torch.tensor(lpips_all).std().item()

    print(f"PSNR: {psnr_mean:.3f} ± {psnr_std:.3f}, SSIM: {ssim_mean:.3f} ± {ssim_std:.3f}, LPIPS: {lpips_mean:.3f} ± {lpips_std:.3f}")
    return {"PSNR": psnr_mean, "SSIM": ssim_mean, "LPIPS": lpips_mean}

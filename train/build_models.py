import deepinv as dinv
import torch 
from torch import nn
from models.DRUNetWrapper import DRUNetWrapper
from models.MPnP import GSPnP


def NoiseLevelEstimator(args, physics, dataset):
  r"""
    The most basic estimation of Noise level estimation for LogPoissonNoise. However, this estimation is directly the formula of generating the measurement
    Thus it generaly fails if we don't have the ground-truth, moreover, it might underestimate the true noise level. Thus we should follow a more structure, `blind`-setting of estimation with a Neural Network
    for more complicated variants, see for example: https://arxiv.org/abs/2210.04866
  """
  res = torch.tensor(0.0).to(args.device)
  for Ax, y in dataset:
    Ax = Ax.to(args.device)

    noise_img = args.N0*torch.exp(-Ax*args.mu)
    res += torch.sqrt(noise_img).mean()

  noise_level = res / len(dataset)
  return noise_level

def build_model_phase1(args, dataloader=None, physics=None) -> nn.Module:
    if args.noise_mode == "Gaussian":
        noise_level_img = args.sigma
    elif args.noise_mode == "Poisson":
        noise_level_img = args.gain
    else:
        # for other cases e.g. LogPoissonNoise (low-dosed CT), GammaNoise, GaussianPoissonNoise, we need to estimate the noise level
        noise_level_img = NoiseLevelEstimator(args=args, physics=physics, dataset=dataloader.dataset)

    model = DRUNetWrapper(in_channels = args.n_channels,
                        out_channels = args.n_channels,
                        nc = (32, 64, 128, 256),
                        nb = args.nb,  
                        device = args.device,
                        act_mode = 's',  # softplus activation function
                        pretrained = None,
                        init_sigma = noise_level_img) 
    return model


def build_final_model(args, channels) -> nn.Module:
    denoiser =dinv.models.DRUNet(in_channels = channels,
                        out_channels = channels,
                        nc = (32, 64, 128, 256),
                        nb = args.nb,   
                        device = args.device,
                        act_mode = 's',  
                        pretrained = None)

    GS = GSPnP(args=args, denoiser=denoiser, detach = False) #Set detach = False ist needed for training
    return GS

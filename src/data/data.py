from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch import nn
import os
import glob

import torchvision
import deepinv as dinv
from pathlib import Path
import time
from deepinv.utils.demo import load_dataset, load_degradation
from deepinv.utils import load_torch_url
import torch
import numpy as np
from copy import deepcopy
import copy
from scipy.optimize import brentq
import h5py
import math
from collections.abc import Sequence

from src.utils.GaussianBlurGenerator import GaussianBlurGenerator
from src.utils.Noise import ShotNoise
from src.utils.Subsample_CT import Subsampling


def _as_path(value):
    r"""
    Normalize a configured filesystem path.
    """
    if value is None or str(value).strip() == "":
        raise ValueError("A data/output path is missing. Set it in the YAML paths section.")
    return Path(value).expanduser().resolve()


def _training_bias(cfg):
    r"""
    Read the measurement bias, falling back to the legacy model setting.
    """
    value = _get_optional(cfg, "training", "bias", None)
    if value is None:
        value = _get_optional(cfg, "model", "bias", 0.0)
    return float(value)


def _get_optional(cfg, section, key, default=None):
    node = getattr(cfg, section, None)
    if node is None:
        return default
    return getattr(node, key, default)


def _require_scalar(value, name):
    if isinstance(value, (Sequence, np.ndarray)) and not isinstance(value, (str, bytes)):
        raise ValueError(
            f"{name} must be a single value when constructing a noise model; "
        )
    return value

# ---- Helper class(es) for easier data generation ----
class LoDoPaBDataset(Dataset):
    r"""
        This function was solely born to mimic the structure of BSDS500Dataset module from deepinv for easier call
        NOTE: in order to use this, the LoDoPaB-Dataset must be downloaded from the original repo. Link: https://zenodo.org/records/3384092
    """

    def __init__(self, root: str | Path, split:str = "train", transform=None):
        super().__init__()
        self.root = root if isinstance(root, Path) else Path(root)
        self.split = split
        self.transform = transform
        
        pattern = os.path.join(self.root, f"ground_truth_{self.split}_*.hdf5")
        files = sorted(glob.glob(pattern))

        if not files:
            raise FileNotFoundError(f"No HDF5 files found for split '{self.split}' in {self.root}")

        self._index = []
        for fpath in files:
            with h5py.File(fpath, 'r') as f:
                n = f['data'].shape[0]
            self._index.extend([(fpath, i) for i in range(n)])

    def __len__(self):
        return len(self._index)
    
    def __getitem__(self, idx):
        fpath, local_idx = self._index[idx]
        with h5py.File(fpath, 'r') as f:
            img = torch.from_numpy(f['data'][local_idx])  

        img = img.unsqueeze(0)  

        if self.transform is not None:
            img = self.transform(img)
        return img
        
def compute_noise_range(dataset, num_samples=50, 
                        min_frac=0.0, max_frac=0.075, step_frac=0.005):
    """
    Scale noise range by signal magnitude, matching [0,1] image convention, since we are NO LONGER in image space anymore!
    """
    if len(dataset) == 0:
        raise ValueError("Dataset is empty. Cannot compute noise range.")
    if num_samples <= 0:
        raise ValueError("Number of samples must be POSITIVE!")

    signals = []
    for i in range(min(num_samples, len(dataset))):
        x, y, *_ = dataset[i]
        signals.append(x.flatten()) # Note that I write x here, since we mainly use it for p2 and p3, thus, the x stands for Ax instead...
    
    signals    = torch.cat(signals)
    signal_max = signals.max().item()   # e.g. ~150

    return {
        "min_noise":   min_frac  * signal_max,
        "max_noise":   max_frac  * signal_max,
        "noise_step":  step_frac * signal_max,
        "signal_max":  signal_max,          # reuse for PSNR max_pixel
    }

class CDC(nn.Module):
    def __init__(self, img_size, device, J=4, mask_type="random", dtype=torch.complex64, seed=None):
        super().__init__()
        self.J = J
        self.img_size = img_size
        self.nfft = img_size * img_size
        self.mask_type = mask_type.lower()
        self.dtype = dtype

        if seed is not None:
            g = torch.Generator(device=device)
            g.manual_seed(seed)
        else:
            g = None

        masks = self.build_mask(device=device, generator=g)
        self.register_buffer("masks", masks)
        self.to(device)

    def build_mask(self, device, generator):
        shape = (self.J, self.img_size, self.img_size)

        if self.mask_type == "random":
            masks = torch.exp(
                2j * torch.pi * torch.rand(self.J, self.img_size, self.img_size, device=device)
            ).to(self.dtype)

        elif self.mask_type == "octanary":
            b1_real = torch.tensor([1, -1, -1j, 1j], dtype=self.dtype, device=device)
            b1_idx = torch.multinomial(
                torch.tensor([0.25, 0.25, 0.25, 0.25], device=device),
                num_samples=self.J * self.img_size * self.img_size,
                replacement=True,
                generator=generator,
            ).view(shape)
            b1 = b1_real[b1_idx].to(self.dtype)

            b2_real = torch.tensor([math.sqrt(2)*0.5, math.sqrt(3)], dtype = self.dtype, device=device)
            b2_idx = torch.multinomial(
                torch.tensor([4/5, 1/5], device=device),
                num_samples=self.J * self.img_size * self.img_size,
                replacement=True,
                generator=generator).view(shape)
            b2 = b2_real[b2_idx].to(self.dtype)

            masks = (b1*b2).to(self.dtype)

        elif self.mask_type == "ternary":
            d_real = torch.tensor([-1, 1, 0], dtype=self.dtype, device=device)
            d_idx = torch.multinomial(
                torch.tensor([1 / 4, 1 / 4, 1 / 2], device=device),
                num_samples=self.J * self.img_size * self.img_size,
                replacement=True,
                generator=generator,
            ).view(shape)
            masks = d_real[d_idx].to(self.dtype)

        else:
            raise ValueError(f"Unknown mask_type: {self.mask_type}")

        return masks

    def linear_forward(self, x):
        masks = self.masks.to(x.device)

        if x.ndim == 2:
            x = x.unsqueeze(0)

        masked = x[:, None, :, :] * masks[None, :, :, :]
        y = torch.fft.fftshift(masked, dim=(-2, -1))
        y = torch.fft.fft2(y, dim=(-2, -1))
        y = torch.fft.ifftshift(y, dim=(-2, -1))
        return y

    def forward(self, x):
        return torch.abs(self.linear_forward(x))

    def adjoint(self, y):
        if y.ndim == 3:
            y = y.unsqueeze(0)

        x = torch.fft.ifftshift(y, dim=(-2, -1))
        x = self.nfft * torch.fft.ifft2(x, dim=(-2, -1))
        x = torch.fft.fftshift(x, dim=(-2, -1))
        x = (self.masks.conj()[None, :, :, :] * x).sum(dim=1)
        return x

class ApplyAToX(Dataset):
    """Returns (A(x) + bias, y, *rest); the HDF5 dataset itself gets no transform."""
    def __init__(self, base, physics_cpu, bias=0.0):
        self.base = base
        self.physics = physics_cpu
        self.bias = bias

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = self.base[i]
        x, y, rest = item[0].to("cpu"), item[1], tuple(item[2:])
        if x.ndim == 3:
            x = x.unsqueeze(0)
        with torch.no_grad():
            Ax = self.physics.A(x).squeeze(0)
        if Ax.ndim == 4:
            Ax = Ax.squeeze(0)
        return (Ax + self.bias, y) + rest

class DenoisedMeasurementDataset(dinv.datasets.HDF5Dataset):
    def __init__(self, dataset, denoiser, sigma, device):
        self.dataset = dataset
        self.denoiser = denoiser
        self.device = device
        self.sigma = sigma

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y = self.dataset[idx]

        with torch.no_grad():
            y = y.to(self.device)
            y = self.denoiser(y.unsqueeze(0), self.sigma).squeeze(0)

        return x, y.cpu()
        
class ResidualDataset(dinv.datasets.HDF5Dataset):
    def __init__(self,path, cfg, physics, **kwargs):
        super().__init__(path=path, **kwargs)
        self.physics = physics
        self.device = torch.device("cpu")
        self.physics = deepcopy(physics).to(self.device)
        self.max_noise = float(cfg.training.max_noise)
        self.min_noise = float(cfg.training.min_noise)
        if self.min_noise < 0 or self.max_noise < self.min_noise:
            raise ValueError(
                "training.min_noise and training.max_noise must satisfy "
                "0 <= min_noise <= max_noise."
            )
        self.operation = cfg.experiments.operation

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        x, y = item[0], item[1]
        x = x.to(self.device)
        y = y.to(self.device)

        if x.ndim == 3:
            x = x.unsqueeze(0)
        elif x.ndim == 4 and x.shape[0] == 1:
            x = x
        else:
            raise ValueError(f"Unexpected x shape: {x.shape}")


        with torch.no_grad():
            Ax = self.physics.A(x).squeeze(0)
        if Ax.ndim == 4 and Ax.shape[0] == 1:
            Ax = Ax.squeeze(0)

        if self.operation in ["Deblurring", "SuperResolution"]:
            min_noise, max_noise = self.min_noise, self.max_noise
        else:
            Ax_max = Ax.max().item()
            min_noise = self.min_noise * Ax_max
            max_noise = self.max_noise * Ax_max

        # Gaussian Noise generation
        noise_level = torch.empty(1, device = self.device).uniform_(min_noise, max_noise)
        noise_3d = noise_level.view(1, 1, 1)
        Ax_noisy = Ax + torch.randn_like(Ax) * noise_3d
        
        return (Ax - y).float(), Ax_noisy.float()

# ---- BASE data generation functions ----
def build_transforms(cfg):
    if cfg.experiments.operation in ['FourierPhaseRetrieval', 'CodedDiffraction', 'Ptychography']:
        def PhaseAmplitudeGeneration(img):
            img = img.to("cpu")
            mag = (img[0] + img[1])/2
            scaled_B = img[2]*2*torch.pi - torch.pi 
            random_shift = torch.FloatTensor(1).uniform_(-torch.pi, torch.pi)*torch.ones_like(img[2])
            scaled_B += random_shift 
            cplx_img = mag*torch.exp(1j*scaled_B) 
            if cfg.experiments.operation == "Ptychography":
                cplx_img = cplx_img.unsqueeze(0)
            return cplx_img.cpu() 
        
        train_transform = transforms.Compose([
                    transforms.RandomCrop(cfg.datasets.img_size),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomApply([transforms.RandomRotation((90, 90))], p=0.5),
                    transforms.ToTensor(),
                    PhaseAmplitudeGeneration])           

        test_transform = transforms.Compose([
        transforms.CenterCrop(cfg.datasets.img_size_test),
        transforms.ToTensor(),
        PhaseAmplitudeGeneration,
    ])     
        
    else:
        to_tensor = [transforms.ToTensor()]
        train_crop = [transforms.RandomCrop(cfg.datasets.img_size)]
        test_crop  = [transforms.CenterCrop(cfg.datasets.img_size_test)]

        train_transform = transforms.Compose(
            train_crop + [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomApply([transforms.RandomRotation((90, 90))], p=0.5),
            ] + to_tensor
        )
        test_transform = transforms.Compose(test_crop + to_tensor)

    if cfg.datasets.n_channels == 1: 
        transform_bw = transforms.Grayscale()
        train_transform = transforms.Compose([transform_bw] + train_transform.transforms)
        test_transform = transforms.Compose([transform_bw] + test_transform.transforms)

    return train_transform, test_transform

def build_noise_model(cfg):
   if cfg.noise.noise_mode == "Poisson":
        noise_level_img = float(_require_scalar(cfg.noise.gain, "noise.gain"))
        noise_model = dinv.physics.PoissonNoise(1 / noise_level_img, clip_positive=True, normalize = True)
   elif cfg.noise.noise_mode == "Gaussian":
        noise_level_img = float(_require_scalar(cfg.noise.sigma, "noise.sigma"))
        noise_model = dinv.physics.GaussianNoise(sigma = noise_level_img)
   elif cfg.noise.noise_mode == "PoissonGaussian":
     # This is a mixture of both noise above, which is more complicated
        gain = float(_require_scalar(cfg.noise.gain, "noise.gain"))
        sigma = float(_require_scalar(cfg.noise.sigma, "noise.sigma"))
        noise_model = dinv.physics.PoissonGaussianNoise(gain=gain, sigma=sigma)
   elif cfg.noise.noise_mode == "LogPoisson":
        N0 = float(_require_scalar(cfg.noise.N0, "noise.N0"))
        mu = float(_require_scalar(cfg.noise.mu, "noise.mu"))
        noise_model = dinv.physics.LogPoissonNoise(N0=N0, mu=mu)  
   elif cfg.noise.noise_mode == "Rician":
        sigma = float(_require_scalar(cfg.noise.sigma, "noise.sigma"))
        noise_model = dinv.physics.RicianNoise(sigma=sigma)
   elif cfg.noise.noise_mode == "ShotNoise":
        alpha = float(_require_scalar(cfg.noise.gain, "noise.gain"))
        noise_model = ShotNoise(alpha=alpha)
        if alpha < 0:
            raise ValueError("ShotNoise requires a non-negative gain parameter.")
   else:
        raise ValueError("Under construction")
   return noise_model

def build_kernel(cfg):
    #---- Superresolution, Deblurring task -----#
    if cfg.experiments.operation not in ("Superresolution", "Deblurring"):
        return None
    
    if cfg.datasets.blur_type == "gaussian_blur":
        psf_size = (cfg.training.blur_kernel_size,  cfg.training.blur_kernel_size)
        kernel_generator = GaussianBlurGenerator(psf_size, sigma_min=cfg.training.blur_sigma, sigma_max=cfg.training.blur_sigma,
                                                            num_channels=cfg.datasets.n_channels,device=cfg.execution.device)
        kernel = kernel_generator.step(batch_size=1)
        kernel_torch = kernel["filter"]
    elif cfg.datasets.blur_type == "motion_blur":
        kernel_torch = load_degradation("Levin09.npy", _as_path(cfg.paths.base_dir) / "degradations" / "kernels", index=cfg.datasets.blur_kernel_idx)
        kernel_torch = kernel_torch.unsqueeze(0).unsqueeze(0).float()
    elif cfg.datasets.blur_type == "uniform_blur":
        kernel_size = _get_optional(cfg, "training", "blur_kernel_size", None)
        if kernel_size is None:
            kernel_size = cfg.datasets.blur_kernel_size
        kernel_torch = torch.ones(
            (cfg.datasets.n_channels, kernel_size, kernel_size),
                device=cfg.execution.device,
            )
    elif cfg.datasets.blur_type == "preload":
            kernel_torch = load_degradation("kernels_12.npy", _as_path(cfg.paths.base_dir) / "degradations" / "kernels", index=cfg.datasets.blur_kernel_idx)
            kernel_torch = kernel_torch.unsqueeze(0).unsqueeze(0).float()    
    else:
        raise ValueError(
            f"Unsupported blur_type={cfg.datasets.blur_type!r} for "
            f"operation={cfg.experiments.operation!r}."
            )

    return kernel_torch

def build_base_data(cfg, train_transform, test_transform):
    """
    Build the underlying image datasets SHARED by training and evaluation.

    For DIV2K, the training and validation splits are used, while the
    DeepInverse BSDS500 test split gives the 68 images CBSD68 test set.
    """
    base_dir = _as_path(cfg.paths.base_dir)
    dataset_name = cfg.datasets.dataset_name
    operation = cfg.experiments.operation

    val_dataset = None

    if operation == "CT" and dataset_name == "LoDoPaB":
        data_dir = _as_path(
            _get_optional(cfg, "paths", "lodopab_dir", base_dir / "LoDoPaB-Master")
        )
        train_dataset = LoDoPaBDataset(
            root=data_dir / "ground_truth_train",
            split="train",
            transform=train_transform,
        )
        val_dataset = LoDoPaBDataset(
            root=data_dir / "ground_truth_validation",
            split="validation",
            transform=test_transform,
        )
        test_dataset = LoDoPaBDataset(
            root=data_dir / "ground_truth_test",
            split="test",
            transform=test_transform,
        )

    else:
        bsds500_dir = base_dir / "BSDS500"
        test_dataset = dinv.datasets.BSDS500(
            bsds500_dir,
            train=False,
            download=True,
            transform=test_transform,
        )

        if dataset_name == "BSDS500":
            base_train = dinv.datasets.BSDS500(
                bsds500_dir, train=True, download=True, transform=None
            )

            generator = torch.Generator().manual_seed(cfg.experiments.seed)
            indices = torch.randperm(len(base_train))
            
            n_val_images = min(40, len(base_train))
            val_indices = indices[-n_val_images:]
            train_indices = indices[:-n_val_images]

            val_dataset = torch.utils.data.Subset(
                dinv.datasets.BSDS500(
                    bsds500_dir, train=True, download=True, transform=test_transform
                ),
                val_indices,
            )
            train_dataset = torch.utils.data.Subset(
                dinv.datasets.BSDS500(
                    bsds500_dir, train=True, download=True, transform=train_transform
                ),
                train_indices,
            )

        elif dataset_name == "DIV2K":
            train_dataset = dinv.datasets.DIV2K(
                base_dir,
                mode="train",
                download=True,
                transform=train_transform,
            )
            val_dataset = dinv.datasets.DIV2K(
                base_dir,
                mode="val",
                download=True,
                transform=test_transform,
            )
        else:
            raise ValueError(
                f"Unsupported dataset_name={dataset_name!r} for operation={operation!r}."
            )

    return train_dataset, test_dataset, val_dataset


def get_physics_by_task(cfg, noise_model, kernel_torch, train=True):
    r"""
        This function generates phyiscs by task given
        :param operation str: the task that are currently getting dealt with
        :param noise_model dinv.physics.NoiseModel: the noise model for the physics
        :param device torch.device: device we are currently working on
        :param kernel_torch torch.kernel: convolutional kernel for specific task 
        :param n_channels torch.float | float: number of channels in image
        :param img_size torch.float | float: size of images to be processed
    """
    img_size = cfg.datasets.img_size if train else cfg.datasets.img_size_test
    device = cfg.execution.device

    if cfg.experiments.operation == "Deblurring":
#------ Deblurring task------------#
        physics = dinv.physics.BlurFFT(
        img_size=(cfg.datasets.n_channels, img_size, img_size),
        filter=kernel_torch,
        device=device,
        noise_model= noise_model)
    
    elif cfg.experiments.operation == "Superresolution":
#------ Super-Resolution task ------#
        factor = cfg.datasets.factor
        physics = dinv.physics.Downsampling(
            img_size=(cfg.datasets.n_channels, img_size, img_size),
            factor=factor,
            filter=kernel_torch,
            device=device,
            noise_model= noise_model)
    elif cfg.experiments.operation == "CodedDiffraction":
#------- Coded Diffraction task ------------------#        
        B = CDC(img_size=img_size, J = cfg.datasets.J, device=cfg.execution.device, mask_type=cfg.datasets.mask_type)
        physics = dinv.physics.Physics(A = B,
                                   noise_model=noise_model,
                                   device=device)
    elif cfg.experiments.operation == "Inpainting":
#------- Inpainting task ------------------# 
        physics = dinv.physics.Inpainting(img_size=(cfg.datasets.n_channels, img_size, img_size),
                                          mask = cfg.datasets.mask_inpaint,
                                          device=device,
                                          noise_model=noise_model)

    elif cfg.experiments.operation == "CT":
#------- CT task -------------------# 
        if train:
            num_angles = cfg.datasets.num_angles
        else:
            num_angles = cfg.datasets.num_angles_test
        base_physics = dinv.physics.Tomography(angles = torch.linspace(0,180, num_angles, device=device),
                                           img_width = img_size, normalize=cfg.datasets.normalize_CT, 
                                           parallel_computation = True,
                                           device = device, noise_model = noise_model)   
        if cfg.datasets.num_angles != cfg.datasets.num_subsample:
            S = Subsampling(num_subsample=cfg.datasets.num_subsample, device=device)
            physics = dinv.physics.LinearPhysics(A=lambda z: S(base_physics.A(z)), device=device,
                                                img_size=(cfg.datasets.n_channels, img_size, img_size), noise_model=noise_model) 
        else:
            physics = base_physics

    return physics

def is_valid_h5(path):
    """Checks if the HDF5 file exists and contains the required datasets."""
    if not path.exists():
        return False
    try:
        with h5py.File(path, 'r') as f:
            return 'x' in f and 'y' in f
    except OSError:
        # File is corrupted or unreadable
        return False


# For phase2 and phase3
def build_data_measurement(cfg, phase, apply_A=True, save_dir= None, example_dataset = False, denoiser=None, sigma = None):
    
    if phase not in {"phase1", "phase2", "phase3"}:
        raise ValueError(f"Unknown training phase {phase!r} | Expected phase1, phase2 or phase3 as input.")
    
    train_transform, test_transform = build_transforms(cfg)
    train_dataset, test_dataset, val_dataset = build_base_data(cfg, train_transform=train_transform, test_transform=test_transform)
    
    kernel_torch_train = build_kernel(cfg)
    kernel_torch_eval = build_kernel(cfg)

    noise_model = build_noise_model(cfg)
    
    physics_train = get_physics_by_task(cfg, noise_model, kernel_torch_train, train=True)
    physics_eval = get_physics_by_task(cfg, noise_model, kernel_torch_eval, train=False)

    cpu_args = deepcopy(cfg)
    cpu_args.execution.device = "cpu"

    kernel_torch_cpu = build_kernel(cpu_args)
    physics_train_cpu = get_physics_by_task(cpu_args, noise_model, kernel_torch_cpu, train=True)
    physics_eval_cpu  = get_physics_by_task(cpu_args, noise_model, kernel_torch_cpu, train=False)

    physics_genarator = None #Init

    vary_noise = bool(_get_optional(cfg, "noise", "vary_noise", False))
    load_physics_generator_params = vary_noise

    if vary_noise:
        if cfg.noise.noise_mode == "Poisson":
            physics_genarator = dinv.physics.generator.GainGenerator(gain_min=cfg.noise.noise_gen_min, gain_max=cfg.noise.noise_gen_max, device=cfg.execution.device)
        elif cfg.noise.noise_mode == "Gaussian" or cfg.noise.noise_mode == "Rician":
            physics_genarator = dinv.physics.generator.SigmaGenerator(sigma_min=cfg.noise.noise_gen_min, sigma_max=cfg.noise.noise_gen_max, device=cfg.execution.device)
        
    if physics_genarator is None:
        if cfg.noise.noise_mode in {"Poisson", "ShotNoise", "PoissonGaussian"}:
            noise_param = _require_scalar(cfg.noise.gain, "noise.gain")
        elif cfg.noise.noise_mode in {"Gaussian", "Rician"}:
            noise_param = _require_scalar(cfg.noise.sigma, "noise.sigma")
        elif cfg.noise.noise_mode == "LogPoisson":
            noise_param = f"N0_{cfg.noise.N0}_mu_{cfg.noise.mu}"
        else:
            noise_param = "Default" # Default value for other noise modes

    if isinstance(noise_param, (list, tuple, np.ndarray)):
        raise ValueError("Select one noise.gain/noise.sigma value before generating measurements.")

    if save_dir is None:
        # ----  Saving logics based on defined noise model ----
        measurement_dir = _as_path(cfg.paths.base_dir) / "measurements" / str(cfg.experiments.operation)
        if isinstance(noise_param, (int, float, np.number)):
            noise_dir_name = f"{float(noise_param):.2f}"
        else:
            noise_dir_name = str(noise_param)
        noise_dir = f"{cfg.noise.noise_mode}_noise"
        if operation == "Deblurring":
            measurement_dir = measurement_dir / noise_dir / noise_dir_name / str(cfg.datasets.blur_type)
        elif operation == "Superresolution":
            measurement_dir = (
                measurement_dir / str(cfg.datasets.dataset_name) / str(cfg.datasets.n_channels)
                / noise_dir / noise_dir_name / str(cfg.datasets.factor)
            )
        elif operation == "CT":
            measurement_dir = (
                measurement_dir / str(cfg.datasets.dataset_name) / str(cfg.datasets.n_channels)
                / noise_dir / noise_dir_name / str(cfg.datasets.num_subsample)
            )
        else:
            measurement_dir = (
                measurement_dir / str(cfg.datasets.dataset_name) / str(cfg.datasets.n_channels)
                / noise_dir / noise_dir_name
            )
    else:
        measurement_dir = Path(save_dir).expanduser().resolve()


    train_save_dir = measurement_dir / "train"
    eval_save_dir  = measurement_dir / "Eval"

    train_dataset_path = train_save_dir / "dinv_dataset0.h5"
    eval_dataset_path  = eval_save_dir  / "dinv_dataset0.h5"

    # Define lock directories
    train_save_dir.mkdir(parents=True, exist_ok=True)
    eval_save_dir.mkdir(parents=True, exist_ok=True)
    train_lock_dir = train_save_dir / "generation.lock"
    eval_lock_dir = eval_save_dir / "generation.lock"

    # Generate Training dataset safely
    #if not train_dataset_path.exists():
    if not is_valid_h5(train_dataset_path):
        try:
            # Atomically attempt to acquire the generation lock
            train_lock_dir.mkdir(exist_ok=False)
            
            # Double check existence now that we own the lock
            if not train_dataset_path.exists():
                train_dataset_path = dinv.datasets.generate_dataset(
                    train_dataset=train_dataset,
                    test_dataset=None,
                    val_dataset=None,
                    physics=physics_train_cpu,
                    device=torch.device("cpu"),
                    save_dir=measurement_dir/"train",
                    train_datapoints=cfg.datasets.n_train_images,
                    num_workers=cfg.training.num_workers,
                    overwrite_existing=True,
                    # This is NEW
                    physics_generator=physics_genarator,
                    save_physics_generator_params=True
                )   
            train_lock_dir.rmdir()  # Release lock
        except FileExistsError:
            print(f"Job {cfg.experiments.operation} is waiting for training dataset generation to complete...")
            while train_lock_dir.exists() or not train_dataset_path.exists():
                time.sleep(5)  # Wait 5 seconds and poll again

    if not is_valid_h5(eval_dataset_path):
        try:
            eval_lock_dir.mkdir(exist_ok=False)
            
            if not eval_dataset_path.exists():
                eval_dataset_path = dinv.datasets.generate_dataset(
                    train_dataset=None,
                    test_dataset=test_dataset,
                    val_dataset=val_dataset,
                    physics=physics_eval_cpu,
                    device=torch.device("cpu"),
                    save_dir=measurement_dir/"Eval",
                    val_datapoints=cfg.datasets.n_val_images,
                    test_datapoints=cfg.datasets.n_test_images,
                    num_workers=cfg.training.num_workers,
                    overwrite_existing=True,
                    physics_generator=physics_genarator,
                    save_physics_generator_params=True
                )   
            eval_lock_dir.rmdir()
        except FileExistsError:
            print(f"Job {cfg.experiments.operation} is waiting for evaluation dataset generation to complete...")
            while eval_lock_dir.exists() or not eval_dataset_path.exists():
                time.sleep(5)
    bias = _training_bias(cfg)
    if apply_A:
        def apply_physics_A(img):
            img = img.to("cpu")
            if img.ndim == 3:
                img = img.unsqueeze(0)
            output = physics_train_cpu.A(img).squeeze(0)

            if output.ndim == 4:
                output = output.squeeze(0)
            return output + bias # Move tensor to device
    
        def apply_physics_A_val(img):
            img = img.to("cpu")
            if img.ndim == 3:
                img = img.unsqueeze(0)
            output = physics_eval_cpu.A(img).squeeze(0)
            
            if output.ndim == 4:
                output = output.squeeze(0)

            return output + bias # Move tensor to device
        
        transforms_mid_train = transforms.Compose([apply_physics_A])
        transforms_mid_eval = transforms.Compose([apply_physics_A_val])
    else:
        transforms_mid_train = None
        transforms_mid_eval = None

    def make_ds(path, split, physics_cpu):
        base = dinv.datasets.HDF5Dataset(path=path, split=split, transform=None,
                                     load_physics_generator_params=load_physics_generator_params)
        return ApplyAToX(base, physics_cpu, bias) if apply_A else base

    if phase == "phase1":
        train_dataset = ResidualDataset(path=train_dataset_path,cfg=cfg,physics=physics_train, split = "train")
        test_dataset = ResidualDataset(path=eval_dataset_path,cfg=cfg,physics=physics_eval, split= "test")
        val_dataset = ResidualDataset(path=eval_dataset_path,cfg=cfg,physics=physics_eval, split = "val")
    else:
        if denoiser is not None:
            train_dataset = DenoisedMeasurementDataset(dinv.datasets.HDF5Dataset(path=train_dataset_path, split = 'train', transform = transforms_mid_train), denoiser, sigma, cfg.execution.device)
            test_dataset = DenoisedMeasurementDataset(dinv.datasets.HDF5Dataset(path=eval_dataset_path, split= "test", transform = transforms_mid_eval), denoiser, sigma, cfg.execution.device)
            val_dataset = DenoisedMeasurementDataset(dinv.datasets.HDF5Dataset(path=eval_dataset_path, split = 'val', transform = transforms_mid_eval), denoiser, sigma, cfg.execution.device)
        else:
            train_dataset = make_ds(train_dataset_path, "train", physics_train_cpu)
            val_dataset   = make_ds(eval_dataset_path,  "val",   physics_eval_cpu)
            test_dataset  = make_ds(eval_dataset_path,  "test",  physics_eval_cpu)
        
        if example_dataset:
            example_dataset = torch.utils.data.Subset(test_dataset, [5])
        
    
    train_dataloader = DataLoader(train_dataset, batch_size=cfg.training.batch_size, num_workers=cfg.training.num_workers, shuffle=True, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=1, num_workers=cfg.training.num_workers, shuffle=False, pin_memory=True)
    test_dataloader = DataLoader(test_dataset, batch_size=1, num_workers=cfg.training.num_workers, shuffle=False, pin_memory=True)  


    
    if phase == "phase1":
        return {
        "physics": physics_train,
        "physics_eval": physics_eval,
        "train_dataloader": train_dataloader,
        "val_dataloader": val_dataloader,
        "test_dataloader": test_dataloader,
        "dataset_path": train_dataset_path,
        "dataset_path_eval": eval_dataset_path
    }
    else:
        if example_dataset:
            if len(test_dataset) <= 5:
                rainse IndexError(f"Intended image from the paper corresponds to the 5-th image from test dataset with respected random seed.")
            example_dataloader = DataLoader(example_dataset, batch_size= 1, num_workers=cfg.training.num_workers, shuffle=False, pin_memory=True) 
            
        else:
            example_dataloader = None
        
        result = {
        "physics": physics_train,
        "physics_eval": physics_eval,
        "train_dataloader": train_dataloader,
        "val_dataloader": val_dataloader,
        "test_dataloader": test_dataloader,
        "dataset_path": train_dataset_path,
        "dataset_path_eval": eval_dataset_path}

        if phase != "phase1":
            result["example_dataloader"] = example_dataloader
        return result



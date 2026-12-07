from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import torch
from omegaconf import OmegaConf
from types import SimpleNamespace
from copy import deepcopy

def load_evaluation_config(config_path):
    r"""
    Load an OmegaConf YAML file and resolve interpolations.
    """

    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation YAML not found: {path}")
    config = OmegaConf.load(path)
    return path, OmegaConf.to_container(config, resolve=True)


def _evaluation_namespace(value):
    r"""
    Recursively convert YAML dictionaries into attribute-accessible objects.
    """

    if isinstance(value, dict):
        return SimpleNamespace(**{
            key: _evaluation_namespace(item) for key, item in value.items()
        })
    if isinstance(value, list):
        return [_evaluation_namespace(item) for item in value]
    return value

def _evaluation_json_safe(value):
    r"""
    Convert common NumPy/PyTorch values into JSON-serializable values.
    """

    if isinstance(value, dict):
        return {str(key): _evaluation_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_evaluation_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)

def _build_table2_args(config_dict, method, gain, run_label, overrides=None):
    r"""
    Build the hybrid config expected by the current data/model builders.
    """

    config = deepcopy(config_dict)
    config.setdefault("noise", {})["gain"] = float(gain)
    config.setdefault("model", {}).setdefault("checkpoint_source", "user")
    config["model"].setdefault("pretrained_root", "./pretrained_models")

    args = _evaluation_namespace(config)

    args.method = method
    args.run_label = run_label
    args.base_dir = Path(args.paths.base_dir).expanduser()
    args.out_dir = Path(args.paths.out_dir).expanduser()
    args.device = str(args.execution.device)
    args.operation = str(args.experiments.operation)
    args.seed = int(args.experiments.seed)
    args.dataset_name = str(args.datasets.dataset_name)
    args.img_size = int(args.datasets.img_size)
    args.img_size_test = int(args.datasets.img_size_test)
    args.n_channels = int(args.datasets.n_channels)
    args.n_train_images = int(args.datasets.n_train_images)
    args.n_val_images = int(args.datasets.n_val_images)
    args.n_test_images = int(args.datasets.n_test_images)
    args.batch_size = int(args.training.batch_size)
    args.num_workers = int(args.training.num_workers)
    args.bias = float(getattr(args.training, "bias", 0.0))
    args.blur_type = str(args.datasets.blur_type)
    args.blur_kernel_size = int(args.training.blur_kernel_size)
    args.blur_sigma = float(args.training.blur_sigma)
    args.blur_kernel_idx = int(getattr(args.datasets, "blur_kernel_idx", 1))
    args.noise_mode = str(args.noise.noise_mode)
    args.gain = float(args.noise.gain)
    args.sigma = float(getattr(args.noise, "sigma", 0.05))
    args.N0 = float(getattr(args.noise, "N0", 4096.0))
    args.mu = float(getattr(args.noise, "mu", 81.35858))
    args.denoiser = str(getattr(args.model, "denoiser", "GSDRUNet"))
    args.nb = int(args.model.nb)
    args.factor = int(getattr(args.datasets, "factor", 2))
    args.num_angles = int(getattr(args.datasets, "num_angles", 180))
    args.num_angles_test = int(getattr(args.datasets, "num_angles_test", 300))
    args.num_subsample = int(getattr(args.datasets, "num_subsample", 180))
    args.J = int(getattr(args.datasets, "J", 4))
    args.compare_init = False

    # ---- MPnP method comparison ----
    mpnp = args.MPnP
    for key in (
        "scale1_range", "sigma1_range", "scale2_range", "sigma2_range",
        "alpha_range", "num_iter", "num_subit", "tol",
    ):
        setattr(args, key, getattr(mpnp, key))
    args.prior_mode = overrides.get("prior_mode") if overrides else None

    # ---- Conventional settings (L2 and Poisson) ----
    conventional = args.Conventional
    for key in (
        "iteration_type", "fidelity_mode", "conv_prior_mode", "pretrained_type",
        "conv_max_iter", "conv_max_iter_ft", "stepsize_range", "lambda_range",
        "noise_lvl_range",
    ):
        setattr(args, key, getattr(conventional, key))
    args.denoised_init = bool(overrides.get("denoised_init", False)) if overrides else False

    # ---- IDBP settings ----
    idbp = args.IDBP
    for key in (
        "idbp_max_iter", "idbp_max_iter_ft", "idbp_delta_step",
        "delta_range", "epsilon_range",
    ):
        setattr(args, key, getattr(idbp, key))

    args.skip_tuning = False
    args.tol = float(getattr(args, "tol", 1.0e-6))
    args.iteration_type = getattr(args, "iteration_type", "ADMM")
    args.conv_max_iter = int(getattr(args, "conv_max_iter", 1500))
    args.conv_max_iter_ft = int(getattr(args, "conv_max_iter_ft", 300))
    args.rician_max_iter = 2000
    args.rician_num_subit = 5

    if overrides:
        for key, value in overrides.items():
            setattr(args, key, value)

    return args

def _table2_run_specs(config_dict):
    r"""
    Expand only method-specific categorical choices.
    """

    experiments = config_dict["experiments"]
    noise = config_dict["noise"]
    methods = experiments["methods"]
    gains = noise["gain"]

    for gain in gains:
        for method in methods:
            method_name = str(method).strip()
            if method_name == "MADMM":
                prior_modes = config_dict["MPnP"]["prior_mode"]
                for prior_mode in prior_modes:
                    label = f"MADMM_prior-{prior_mode}"
                    yield method_name, float(gain), label, {"prior_mode": prior_mode}

            elif method_name == "IDBP":
                yield method_name, float(gain), "IDBP", {}

            elif method_name == "Conventional":
                conventional = config_dict["Conventional"]
                for fidelity in conventional["fidelity_mode"]:
                    for prior in conventional["conv_prior_mode"]:
                        for denoised_init in conventional["denoised_init"]:
                            label = (
                                f"Conventional_fidelity-{fidelity}_prior-{prior}_"
                                f"denoised-init-{int(bool(denoised_init))}"
                            )
                            yield method_name, float(gain), label, {
                                "fidelity_mode": fidelity,
                                "conv_prior_mode": prior,
                                "denoised_init": bool(denoised_init),
                            }
            else:
                raise ValueError(
                    f"Unsupported Table comparison method {method_name!r}. "
                    "Supported methods are MADMM, IDBP, and Conventional."
                )




# -------- For the Table 3: CodedDiffraction --------
def _build_cdp_args(config_dict, method, gain, run_label, overrides=None):
    r"""
    Build the args for the third table.
    """

    config = deepcopy(config_dict)
    config.setdefault("noise", {})["gain"] = float(gain)
    args = _evaluation_namespace(config)

    args.method = str(method)
    args.run_label = str(run_label)
    args.base_dir = Path(args.paths.base_dir).expanduser()
    args.out_dir = Path(args.paths.out_dir).expanduser()
    args.device = str(args.execution.device)
    args.operation = str(args.experiments.operation)
    args.seed = int(args.experiments.seed)

    args.dataset_name = str(args.datasets.dataset_name)
    args.img_size = int(args.datasets.img_size)
    args.img_size_test = int(args.datasets.img_size_test)
    args.n_channels = int(args.datasets.n_channels)
    args.n_train_images = int(args.datasets.n_train_images)
    args.n_val_images = int(args.datasets.n_val_images)
    args.n_test_images = int(args.datasets.n_test_images)
    args.batch_size = int(args.training.batch_size)
    args.num_workers = int(args.training.num_workers)
    args.J = int(args.datasets.J)
    args.mask_type = str(args.datasets.mask_type)

    args.noise_mode = str(args.noise.noise_mode)
    args.gain = float(args.noise.gain)
    args.nb = int(args.model.nb)
    args.use_model = str(args.model.use_model)
    args.checkpoint_source = str(getattr(args.model, "checkpoint_source", "user"))
    args.pretrained_root = Path(
        getattr(args.model, "pretrained_root", "./pretrained_models")
    ).expanduser()

    # CDP measurement model settings.
    mpnp = args.MPnP
    args.scale_MADMM = float(mpnp.scale_MADMM)
    args.sigma_MADMM = float(mpnp.sigma_MADMM)
    args.alpha_MADMM_range = list(mpnp.alpha_MADMM_range)
    args.prior_mode = str(mpnp.prior_mode)
    args.num_init_ADMM = int(mpnp.num_init_ADMM)
    args.num_it_ADMM = int(mpnp.num_it_ADMM)
    args.num_subit_ADMM = int(mpnp.num_subit_ADMM)
    args.tol = float(mpnp.tol)
    args.skip_tuning = False

    # AF settings. Optional values are copied only if explicitly present.
    af = args.AF
    for key in (
        "num_init_AF", "num_it_AF", "tol_AF", "regularized_AF",
        "alpha_AF_range", "noise_lvl_range",
    ):
        if hasattr(af, key):
            setattr(args, key, getattr(af, key))
    if hasattr(af, "denoise_init"):
        args.denoise_init = bool(
            overrides.get("denoise_init", False) if overrides else False
        )

    if overrides:
        for key, value in overrides.items():
            setattr(args, key, value)

    return args


def _cdp_run_specs(config_dict):
    """
    Expand submitted Table 3 into its intended algorithm variants.

    The ternary mask is fixed in datasets.mask_type. Each gain produces:
    one MADMM + TV run, one AF + TV run, and one denoised-initialization AF run.
    """
    experiments = config_dict["experiments"]
    methods = experiments["methods"]
    gains = config_dict["noise"]["gain"]

    for gain in gains:
        for method in methods:
            method_name = str(method).strip()
            if method_name == "MADMM":
                yield (
                    method_name,
                    float(gain),
                    "MADMM_prior-TV",
                    {"prior_mode": "TV"},
                )
            elif method_name == "AF":
                af = config_dict["AF"]
                denoise_choices = af["denoise_init"]
                for denoise_init in denoise_choices:
                    label = (
                        "AF_denoised-init-" if bool(denoise_init)
                        else "AF_TV_denoised-init-"
                    ) + str(int(bool(denoise_init)))
                    yield (
                        method_name,
                        float(gain),
                        label,
                        {"denoise_init": bool(denoise_init)},
                    )
            else:
                raise ValueError(
                    f"Unsupported CDP method {method_name!r}; "
                    "supported methods are MADMM and AF."
                )


def validate_cdp_config(config_dict):
    r"""
    Validate the submitted CDP YAML!
    """

    required_sections = (
        "experiments", "datasets", "noise", "paths", "execution",
        "training", "model", "MPnP", "AF",
    )
    missing_sections = [
        section for section in required_sections if section not in config_dict
    ]
    if missing_sections:
        raise ValueError(
            "CDP evaluation YAML is missing sections: "
            + ", ".join(missing_sections)
        )

    if config_dict["datasets"].get("mask_type") != "ternary":
        raise ValueError(
            "The submitted-paper Table 3 configuration must use mask_type: ternary."
        )

    if set(config_dict["noise"].get("gain", [])) != {10, 20, 30}:
        raise ValueError(
            "The submitted-paper Table 3 configuration expects gains 10, 20, and 30."
        )

    af_required_by_current_runner = ("num_init_AF", "tol_AF")
    missing_af = [
        key for key in af_required_by_current_runner
        if key not in config_dict["AF"]
    ]
    # A denoised AF run also needs a noise-level sweep for sub_find_best_sigma.
    if True in config_dict["AF"].get("denoise_init", []):
        if "noise_lvl_range" not in config_dict["AF"]:
            missing_af.append("noise_lvl_range")

    return {
        "missing_af_parameters": missing_af,
        "ready_for_full_execution": not missing_af,
    }
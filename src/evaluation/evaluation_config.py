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
    Recursively convert YAML dictionaries to attribute-accessible objects.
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
        return {
            str(key): _evaluation_json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_evaluation_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _build_table2_args(config_dict, method, gain, run_label, overrides=None):
    r"""
    Build the legacy argument namespace used by the Table 2 routines.
    """

    config = deepcopy(config_dict)
    config.setdefault("noise", {})["gain"] = float(gain)
    config.setdefault("model", {}).setdefault("checkpoint_source", "user")
    config["model"].setdefault("pretrained_root", "./pretrained_models")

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

    mpnp = args.MPnP
    for key in (
        "scale1_range", "sigma1_range", "scale2_range", "sigma2_range",
        "alpha_range", "num_iter", "num_subit", "tol",
    ):
        setattr(args, key, getattr(mpnp, key))
    args.prior_mode = overrides.get("prior_mode") if overrides else None

    conventional = args.Conventional
    for key in (
        "iteration_type", "fidelity_mode", "conv_prior_mode", "pretrained_type",
        "conv_max_iter", "conv_max_iter_ft", "stepsize_range", "lambda_range",
        "noise_lvl_range",
    ):
        setattr(args, key, getattr(conventional, key))
    args.g_first = bool(getattr(conventional, "g_first", False))
    args.denoised_init = (
        bool(overrides.get("denoised_init", False)) if overrides else False
    )

    idbp = args.IDBP
    for key in (
        "idbp_max_iter", "idbp_max_iter_ft", "idbp_delta_step",
        "delta_range", "epsilon_range",
    ):
        setattr(args, key, getattr(idbp, key))

    if hasattr(idbp, "delta_range"):
        args.delta_range = idbp.delta_range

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
    """Expand method-specific categorical choices for Table 2."""
    experiments = config_dict["experiments"]
    noise = config_dict["noise"]
    methods = experiments["methods"]

    for gain in noise["gain"]:
        for method in methods:
            method_name = str(method).strip()
            if method_name == "MADMM":
                for prior_mode in config_dict["MPnP"]["prior_mode"]:
                    yield (
                        method_name,
                        float(gain),
                        f"MADMM_prior-{prior_mode}",
                        {"prior_mode": prior_mode},
                    )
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
                    f"Unsupported Table 2 method {method_name!r}. "
                    "Supported methods are MADMM, IDBP, and Conventional."
                )


def _normalize_cdp_config(config_dict):
    r"""
    Normalize known Table 3 YAML spelling/pluralization variants.
    """
    config = deepcopy(config_dict)
    experiments = config.setdefault("experiments", {})
    if "methods" not in experiments and "method" in experiments:
        experiments["methods"] = experiments["method"]

    if "model" not in config and "models" in config:
        config["model"] = config["models"]

    af = config.setdefault("AF", {})
    if "regularized_AF" not in af and "regularize_AF" in af:
        af["regularized_AF"] = af["regularize_AF"]

    return config


def _build_cdp_args(config_dict, method, gain, run_label, overrides=None):
    r"""
    Build the legacy argument namespace used by the Table 3 CDP routines.
    """

    config = _normalize_cdp_config(config_dict)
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
    args.checkpoint_source = str(
        getattr(args.model, "checkpoint_source", "user")
    )
    args.pretrained_root = Path(
        getattr(args.model, "pretrained_root", "./pretrained_models")
    ).expanduser()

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

    af = args.AF
    args.num_it_AF = int(af.num_it_AF)
    args.regularized_AF = bool(af.regularized_AF)

    if getattr(af, "alpha_AF_range", None) is not None:
        args.alpha_AF_range = list(af.alpha_AF_range)
    if getattr(af, "num_init_AF", None) is not None:
        args.num_init_AF = int(af.num_init_AF)
    if getattr(af, "tol_AF", None) is not None:
        args.tol_AF = float(af.tol_AF)
    if getattr(af, "noise_lvl_range", None) is not None:
        args.noise_lvl_range = list(af.noise_lvl_range)
    args.denoise_init = bool(
        overrides.get("denoise_init", False) if overrides else False
    )

    if overrides:
        for key, value in overrides.items():
            setattr(args, key, value)
    return args


def _cdp_run_specs(config_dict):
    r"""
    Expand submitted Table 3: ternary mask, three gains, three variants/gain.
    """

    config = _normalize_cdp_config(config_dict)
    methods = config["experiments"]["methods"]
    gains = config["noise"]["gain"]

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
                for denoise_init in config["AF"]["denoise_init"]:
                    label = (
                        "AF_denoised-init-1" if bool(denoise_init)
                        else "AF_TV_denoised-init-0"
                    )
                    yield (
                        method_name,
                        float(gain),
                        label,
                        {"denoise_init": bool(denoise_init)},
                    )
            else:
                raise ValueError(
                    f"Unsupported Table 3 method {method_name!r}; "
                    "supported methods are MADMM and AF."
                )


def validate_cdp_config(config_dict):
    r"""
    Validate the submitted Table 3 configuration.
    """
    
    config = _normalize_cdp_config(config_dict)
    required_sections = (
        "experiments", "datasets", "noise", "paths", "execution",
        "training", "model", "MPnP", "AF",
    )
    missing_sections = [
        section for section in required_sections if section not in config
    ]
    if missing_sections:
        raise ValueError(
            "Table 3 CDP YAML is missing sections: "
            + ", ".join(missing_sections)
        )

    experiments = config["experiments"]
    if "methods" not in experiments:
        raise ValueError("Table 3 experiments must define method(s).")
    if config["datasets"].get("mask_type") != "ternary":
        raise ValueError(
            "Submitted-paper Table 3 must use datasets.mask_type: ternary."
        )
    if set(config["noise"].get("gain", [])) != {10, 20, 30}:
        raise ValueError(
            "Submitted-paper Table 3 expects gains 10, 20, and 30."
        )

    methods = {str(method).strip() for method in experiments["methods"]}
    unsupported = methods.difference({"MADMM", "AF"})
    if unsupported:
        raise ValueError(f"Unsupported Table 3 methods: {sorted(unsupported)}")

    mpnp = config["MPnP"]
    for key in (
        "scale_MADMM", "sigma_MADMM", "alpha_MADMM_range",
        "num_init_ADMM", "num_it_ADMM", "num_subit_ADMM", "tol",
    ):
        if key not in mpnp:
            raise ValueError(f"Table 3 MPnP section is missing {key!r}.")

    af = config["AF"]
    if "denoise_init" not in af:
        raise ValueError("Table 3 AF section must define denoise_init.")

    missing_af = []
    if "AF" in methods:
        for key in ("num_init_AF", "tol_AF"):
            if af.get(key) is None:
                missing_af.append(key)
        if bool(af.get("regularized_AF", False)) and af.get("alpha_AF_range") is None:
            missing_af.append("alpha_AF_range")
        if any(bool(item) for item in af["denoise_init"]):
            if af.get("noise_lvl_range") is None:
                missing_af.append("noise_lvl_range")

    if missing_af:
        print(
            "Table 3 configuration is not ready for full execution. "
            "Missing AF settings (please supply the experiment values): "
            + ", ".join(missing_af),
            flush=True,
        )
        return False

    return True

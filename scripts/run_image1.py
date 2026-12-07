import argparse
from pathlib import Path
from types import SimpleNamespace

import deepinv as dinv
import matplotlib
import torch

from scripts.comparison_act import (
    _load_measurement_model,
    _load_pure_denoiser_init,
    build_denoiser,
)
from scripts.run_comparison import _set_random_seed
from src.algorithms.ADMM import Poisson_ADMM
from src.algorithms.BPnP import B_PnP
from src.algorithms.IDBP import Autotuned_IDBP
from src.algorithms.MPnP import ADMM
from src.data.data import build_kernel, build_noise_model, build_transforms, get_physics_by_task
from src.evaluation.evaluation_config import _evaluation_namespace, load_evaluation_config
from src.models.build_models import build_final_model
from src.utils.metrics import LPIPS


def _l2_admm(y, physics, prior, settings, stepsize, prior_strength, sigma=None):
    
    def initialize(measurement, operator):
        x0 = operator.A_adjoint(measurement).clamp_min(1e-8)
        z0 = torch.zeros_like(x0) if sigma is not None else measurement.clone()
        return x0, z0

    model = dinv.optim.optim_builder(
        iteration="ADMM",
        prior=prior,
        data_fidelity=dinv.optim.L2(),
        params_algo={"stepsize": stepsize, "g_param": sigma, "lambda": prior_strength, "beta": 1.0},
        max_iter=settings.num_iter,
        early_stop=True,
        crit_conv="residual",
        thres_conv=settings.tol,
        custom_init=initialize,
        verbose=False,
    ).eval()
    return model(y, physics)


def _plot_grid(panels, plot_cfg, output, kernel):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1.inset_locator import mark_inset

    fig, axes = plt.subplots(2, 5, figsize=(15, 6.7), layout="constrained")
    try:
        for index, (ax, (label, image, score)) in enumerate(zip(axes.flat, panels, strict=True)):
            rgb = image.detach().cpu().squeeze(0).clamp(0, 1).permute(1, 2, 0).numpy()
            ax.imshow(rgb, origin="upper")
            ax.set_axis_off()
            ax.text(0.5, -0.035, f"({chr(97 + index)}) {label}",
                    ha="center", va="top", fontsize=11, transform=ax.transAxes)

            inset = ax.inset_axes([0.62, 0.62, 0.35, 0.35])
            inset.imshow(rgb, origin="upper")
            inset.set_xlim(*plot_cfg.zoom_x)
            inset.set_ylim(*reversed(plot_cfg.zoom_y))
            inset.set_xticks([])
            inset.set_yticks([])
            for spine in inset.spines.values():
                spine.set_color("blue")
                spine.set_linewidth(1.5)
            _, connector1, connector2 = mark_inset(
                ax, inset, loc1=2, loc2=4, fc="none", ec="blue", lw=1.5,
            )
            connector1.set_visible(False)
            connector2.set_visible(False)

            ax.text(0.97, 0.035, "LPIPS" if score is None else f"{score:.3f}",
                    color="white", ha="right", va="bottom", fontsize=10,
                    bbox={"facecolor": "#333333", "alpha": 0.85, "edgecolor": "none", "pad": 3},
                    transform=ax.transAxes)

            if index == 1 and plot_cfg.show_kernel:
                kernel_ax = ax.inset_axes([0, 0, 0.30, 0.30])
                kernel_ax.imshow(kernel.detach().cpu()[0, 0], cmap="gray", interpolation="nearest")
                kernel_ax.set_xticks([])
                kernel_ax.set_yticks([])

        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


@torch.no_grad()
def run_image1(cfg):
    _set_random_seed(int(cfg.experiments.seed), cfg.execution.device)
    args = SimpleNamespace(
        experiments=cfg.experiments, paths=cfg.paths, datasets=cfg.datasets,
        execution=cfg.execution, model=cfg.model, operation=cfg.experiments.operation,
        device=cfg.execution.device, n_channels=cfg.datasets.n_channels,
        img_size_test=cfg.datasets.img_size_test, denoiser=cfg.model.denoiser,
        prior_mode="TV", conv_prior_mode="TV",
    )
    measurement_model = _load_measurement_model(args, build_final_model(cfg, args.n_channels))
    preprocessing_model = _load_pure_denoiser_init(args)
    object_denoiser = build_denoiser(args).eval()

    _, test_transform = build_transforms(cfg)
    dataset = dinv.datasets.BSDS500(
        Path(cfg.paths.base_dir).expanduser() / "BSDS500",
        train=False, download=True, transform=test_transform,
    )
    index = cfg.datasets.test_index
    if not 0 <= index < len(dataset):
        raise IndexError(f"CBSD68 index {index} is outside the available {len(dataset)} images.")
    print(f"CBSD68 index {index}: {dataset.file_list[index].name}", flush=True)
    truth = dataset[index].unsqueeze(0).to(args.device)
    kernel = build_kernel(cfg).to(args.device)
    physics = get_physics_by_task(cfg, build_noise_model(cfg), kernel, train=False)

    _set_random_seed(int(cfg.experiments.seed), args.device)
    measurement = physics(truth)
    adjoint = physics.A_adjoint(measurement)

    methods = cfg.methods
    print("Reconstructing Figure 1 panels", flush=True)

    def learned_fidelity(settings, prior_mode, denoiser=None):
        run_args = SimpleNamespace(operation=args.operation, tol=settings.tol)
        estimate, *_ = ADMM(
            run_args, x0=adjoint, y_m=measurement, physics=physics, model=measurement_model,
            prior_mode=prior_mode, denoiser=denoiser, regularized=True, **{
                key: value for key, value in vars(settings).items() if key != "tol"
            },
        )
        return estimate

    norm_squared = physics.compute_norm(
        torch.rand_like(adjoint), max_iter=10000, tol=1e-6, squared=True, verbose=False,
    ).item()
    l2_scale = 1.1 * norm_squared
    tv = dinv.optim.TVPrior(n_it_max=100)
    mpnp_tv = learned_fidelity(methods.mpnp_tv, "TV")
    l2_tv = _l2_admm(measurement, physics, tv, methods.l2_tv, 1 / l2_scale, getattr(methods.l2_tv, "lambda"))

    poisson_tv, _ = Poisson_ADMM(
        args, x0=adjoint, y=measurement, physics=physics, xt=truth,
        regularized=True, prior_mode="TV", **vars(methods.poisson_tv),
    )
    pre = methods.preprocessing

    denoised = preprocessing_model(measurement, sigma=pre.sigma_pre)
    pre_l2_tv = _l2_admm(denoised, physics, tv, pre, 1 / l2_scale, getattr(pre, "lambda"))

    idbp = methods.idbp
    estimate_idbp, _ = Autotuned_IDBP(args, kernel, object_denoiser, physics, idbp.delta)(
        measurement, num_it=idbp.num_iter, sigma=idbp.sigma,
        eps=idbp.epsilon, delta_eps=idbp.delta_epsilon, t=idbp.t,
    )
    mpnp_pnp = learned_fidelity(methods.mpnp_pnp, "pretrained", object_denoiser)
    l2_pnp = _l2_admm(
        measurement, physics, dinv.optim.PnP(object_denoiser), methods.l2_pnp,
        1 / l2_scale, l2_scale, sigma=methods.l2_pnp.sigma,
    )
    pnp = methods.poisson_pnp
    poisson_pnp = B_PnP(
        adjoint, measurement, pnp.sigma, physics, object_denoiser,
        lamb=getattr(pnp, "lambda"), num_iter=pnp.num_iter, xt=truth,
    )

    images = [
        ("Ground truth", truth),
        ("Measurement", measurement),
        ("MPnP + TV", mpnp_tv),
        (r"$L_2$ + TV", l2_tv),
        ("Poisson + TV", poisson_tv),
        (r"Denoised + $L_2$ + TV", pre_l2_tv),
        ("Autotuned IDBP", estimate_idbp),
        ("MPnP + PnP", mpnp_pnp),
        (r"$L_2$ + PnP", l2_pnp),
        ("Poisson + PnP", poisson_pnp),
    ]
    lpips = LPIPS(net_type="alex", device=args.device)
    panels = [(images[0][0], truth, None)]
    for label, estimate in images[1:]:
        score = lpips(estimate, truth).item()
        panels.append((label, estimate, score))
        console_label = label.replace("$", "")
        print(f"{console_label}: LPIPS {score:.6f}", flush=True)

    output = Path(cfg.paths.out_dir).expanduser() / cfg.experiments.name / "image1_deblurring.png"
    _plot_grid(panels, cfg.plot, output, kernel)
    print(f"Saved {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/evaluation/image1_deblurring.yaml"))
    args = parser.parse_args()
    _, config = load_evaluation_config(args.config)
    run_image1(_evaluation_namespace(config))


if __name__ == "__main__":
    main()

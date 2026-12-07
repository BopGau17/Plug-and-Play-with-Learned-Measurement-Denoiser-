import argparse
from pathlib import Path
from types import SimpleNamespace

import deepinv as dinv
import matplotlib
import torch

from scripts.comparison_act import _load_measurement_model
from scripts.run_comparison import _set_random_seed
from src.algorithms.MPnP import ADMM
from src.algorithms.RicianTV import RicianTV
from src.data.data import build_noise_model, build_transforms, get_physics_by_task
from src.evaluation.evaluation_config import _evaluation_namespace, load_evaluation_config
from src.models.build_models import build_final_model


def _plot_grid(panels, plot_cfg, output):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1.inset_locator import mark_inset

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), layout="constrained")
    try:
        for index, (ax, (label, image, score)) in enumerate(zip(axes, panels, strict=True)):
            gray = image.detach().cpu()[0, 0].numpy()
            ax.imshow(gray, cmap="gray", vmin=0, vmax=1, origin="upper")
            ax.set_axis_off()
            ax.text(0.5, -0.035, f"({chr(97 + index)}) {label}",
                    ha="center", va="top", fontsize=11, transform=ax.transAxes)

            inset = ax.inset_axes([0.70, 0.70, 0.28, 0.28])
            inset.imshow(gray, cmap="gray", vmin=0, vmax=1, origin="upper")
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

            ax.text(0.97, 0.035, "PSNR" if score is None else f"{score:.2f} dB",
                    color="white", ha="right", va="bottom", fontsize=10,
                    bbox={"facecolor": "#333333", "alpha": 0.85, "edgecolor": "none", "pad": 3},
                    transform=ax.transAxes)

        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


@torch.no_grad()
def run_image2(cfg):
    device = cfg.execution.device
    seed = int(cfg.experiments.seed)
    _set_random_seed(seed, device)

    model = _load_measurement_model(cfg, build_final_model(cfg, cfg.datasets.n_channels))

    _, transform = build_transforms(cfg)
    dataset = dinv.datasets.BSDS500(
        Path(cfg.paths.base_dir).expanduser() / "BSDS500",
        train=False, download=True, transform=transform,
    )
    index = cfg.datasets.test_index
    if not 0 <= index < len(dataset):
        raise IndexError(f"CBSD68 index {index} is outside the available {len(dataset)} images.")
    print(f"CBSD68 index {index}: {dataset.file_list[index].name}", flush=True)
    truth = dataset[index].unsqueeze(0).to(device)
    physics = get_physics_by_task(cfg, build_noise_model(cfg), kernel_torch=None, train=False)

    _set_random_seed(seed, device)
    measurement = physics(truth)
    fbp = physics.fbp(measurement)
    adjoint = physics.A_adjoint(measurement)

    methods = cfg.methods
    learned = methods.mpnp_tv
    print("Reconstructing MPnP + TV", flush=True)

    estimate, _ = ADMM(
        SimpleNamespace(operation=cfg.experiments.operation, tol=learned.tol),
        x0=adjoint, y_m=measurement, physics=physics, model=model,
        prior_mode="TV", regularized=True, num_iter=learned.num_iter,
        num_subit=learned.num_subit, alpha=learned.alpha, scale=learned.scale, sigma1=learned.sigma1,
    )

    print("Reconstructing L2 + TV", flush=True)
    l2 = methods.l2_tv

    spec_norm = physics.compute_norm(torch.ones_like(truth), squared=True, verbose=False).item()
    l2_reconstruction = dinv.optim.PGD(
        data_fidelity=dinv.optim.L2(),
        prior=dinv.optim.TVL1Prior(n_it_max=l2.tv_max_iter),
        params_algo={
            "stepsize": 1 / (l2.step_safety_factor * spec_norm),
            "lambda": l2.lambda_reg,
            "g_param": None,
            "beta": l2.beta,
        },
        max_iter=l2.max_iter, early_stop=l2.early_stop,
    ).eval()(measurement, physics)

    print("Reconstructing Rician + TV", flush=True)

    rician_reconstruction = RicianTV(
        y=measurement, physics=physics, sigma=cfg.noise.sigma, x_init=fbp,
        **vars(methods.rician_tv),
    )

    panels = [("Ground truth", truth, None)]
    psnr = dinv.metric.PSNR(max_pixel=1.0)

    for label, reconstruction in (
        ("FBP", fbp),
        ("MPnP + TV", estimate),
        ("L2 + TV", l2_reconstruction),
        ("Rician + TV", rician_reconstruction),
    ):
        score = psnr(reconstruction, truth).item()
        panels.append((label, reconstruction, score))
        print(f"{label}: PSNR {score:.2f} dB", flush=True)

    output = Path(cfg.paths.out_dir).expanduser() / cfg.experiments.name / "image2_ct.png"
    _plot_grid(panels, cfg.plot, output)
    print(f"Saved {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/evaluation/image2_ct.yaml"))
    args = parser.parse_args()
    _, config = load_evaluation_config(args.config)
    run_image2(_evaluation_namespace(config))


if __name__ == "__main__":
    main()

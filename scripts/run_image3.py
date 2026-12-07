import argparse
from pathlib import Path
from types import SimpleNamespace

import deepinv as dinv
import matplotlib
import torch

from scripts.comparison_act import _load_measurement_model, _load_pure_denoiser_init
from scripts.run_comparison import _set_random_seed
from src.algorithms.AmplitudeFlow import FBS_new, complex_sign, complex_tv_prox, spectral_init
from src.algorithms.MPnP import ADMM_CD
from src.data.data import CDC, build_noise_model, build_transforms
from src.evaluation.evaluation_config import _evaluation_namespace, load_evaluation_config
from src.models.build_models import build_final_model
from src.utils.metrics import PSNR_P


def _amplitude_flow(initial, measurement, masks, settings):
    def gradient(estimate):
        field = masks.linear_forward(estimate)
        return masks.adjoint(field - measurement * complex_sign(field))

    def prox(estimate):
        return complex_tv_prox(estimate, gamma=settings.gamma)

    estimate, _ = FBS_new(
        x0=initial, y=measurement, grad=gradient, num_subit=settings.num_iter,
        a=4 * masks.img_size**2, eps=settings.tol, regularized=True, prox=prox,
    )
    return estimate


def _plot_grid(panels, plot_cfg, output):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1.inset_locator import mark_inset, zoomed_inset_axes

    fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained")
    try:

        for row, (row_label, cmap, low, high) in enumerate((
            ("Amplitude", "gray", 0, 1),
            ("Phase", plot_cfg.phase_cmap, -torch.pi, torch.pi),
        )):
            for col, (label, estimate, amp_psnr, phase_psnr) in enumerate(panels):
                ax = axes[row, col]
                values = estimate.abs() if row == 0 else estimate.angle()
                pixels = values[0].detach().cpu().numpy()
                colors = {"cmap": cmap, "vmin": low, "vmax": high, "origin": "upper"}
                ax.imshow(pixels, **colors)
                ax.set_axis_off()
                letter = chr(97 + row * len(panels) + col)
                ax.text(0.5, -0.035, f"({letter}) {label}\n({row_label})",
                        ha="center", va="top", fontsize=11, transform=ax.transAxes)

                inset = zoomed_inset_axes(
                    ax, zoom=plot_cfg.zoom_factor, loc=plot_cfg.zoom_location, borderpad=0.25,
                )
                inset.imshow(pixels, **colors)
                inset.set_xlim(*plot_cfg.zoom_x)
                inset.set_ylim(*reversed(plot_cfg.zoom_y))
                inset.set_xticks([])
                inset.set_yticks([])
                for spine in inset.spines.values():
                    spine.set_color("blue")
                    spine.set_linewidth(2)
                _, connector1, connector2 = mark_inset(
                    ax, inset, loc1=2, loc2=4, fc="none", ec="blue", lw=1,
                )
                connector1.set_visible(False)
                connector2.set_visible(False)

                score = amp_psnr if row == 0 else phase_psnr
                ax.text(0.97, 0.035, "PSNR" if score is None else f"{score:.3f} dB",
                        color="white", ha="right", va="bottom", fontsize=10,
                        bbox={"facecolor": "#333333", "alpha": 0.85, "edgecolor": "none", "pad": 3},
                        transform=ax.transAxes)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


@torch.no_grad()
def run_image3(cfg):
    device = cfg.execution.device
    seed = int(cfg.experiments.seed)
    _set_random_seed(seed, device)

    measurement_model = _load_measurement_model(cfg, build_final_model(cfg, channels=1))
    preprocessing_model = _load_pure_denoiser_init(cfg)

    _, transform = build_transforms(cfg)
    dataset = dinv.datasets.BSDS500(
        Path(cfg.paths.base_dir).expanduser() / "BSDS500",
        train=False, download=True, transform=transform,
    )
    index = cfg.datasets.test_index
    if not 0 <= index < len(dataset):
        raise IndexError(f"CBSD68 index {index} is outside the available {len(dataset)} images.")
    print(f"CBSD68 index {index}: {dataset.file_list[index].name}", flush=True)

    image_size = cfg.datasets.img_size_test
    masks = CDC(image_size, "cpu", J=cfg.datasets.J, mask_type=cfg.datasets.mask_type, seed=seed)
    physics = dinv.physics.Physics(A=masks, noise_model=build_noise_model(cfg)).to(device)
    _set_random_seed(seed, device)
    truth = dataset[index].unsqueeze(0).to(device)
    measurement = physics(truth)

    methods = cfg.methods
    denoised_measurement = preprocessing_model(measurement, sigma=methods.denoised_af_tv.sigma_pre)
    args = SimpleNamespace(device=device, img_size_test=image_size)

    _set_random_seed(seed, device)
    raw_initial = spectral_init(args, measurement, masks, num_iter=methods.spectral_init_iters)
    _set_random_seed(seed, device)
    denoised_initial = spectral_init(
        args, denoised_measurement, masks, num_iter=methods.spectral_init_iters,
    )

    print("Reconstructing AF + TV", flush=True)
    af = _amplitude_flow(raw_initial, measurement, masks, methods.af_tv)
    print("Reconstructing MPnP + TV", flush=True)
    mpnp, *_ = ADMM_CD(
        args, x0=raw_initial, y_m=measurement, physics=physics, our_model=measurement_model, B=masks,
        mode="TV", regularized=True, **vars(methods.mpnp_tv),
    )
    print("Reconstructing denoised AF + TV", flush=True)
    denoised_af = _amplitude_flow(denoised_initial, denoised_measurement, masks, methods.denoised_af_tv)

    amplitude_psnr = dinv.metric.PSNR(max_pixel=None)
    phase_psnr = PSNR_P()
    snr = dinv.metric.SNR()
    panels = [("Ground truth", truth, None, None)]
    for label, estimate in (
        ("AF + TV", af), ("MPnP + TV", mpnp), ("Denoised + AF + TV", denoised_af),
    ):

        aligned = phase_psnr._align_global_phase(estimate, truth)
        amp_score = amplitude_psnr(estimate.abs().unsqueeze(1), truth.abs().unsqueeze(1)).item()
        phase_score = phase_psnr(estimate, truth).item()
        snr_score = snr(aligned, truth).item()
        print(f"{label} | PSNR_amp {amp_score:.3f} dB | PSNR_phase {phase_score:.3f} dB | "
              f"SNR {snr_score:.3f} dB", flush=True)
        panels.append((label, aligned, amp_score, phase_score))

    output = Path(cfg.paths.out_dir).expanduser() / cfg.experiments.name / "image3_cdp.png"
    _plot_grid(panels, cfg.plot, output)
    print(f"Saved {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/evaluation/image3_cdp.yaml"))
    args = parser.parse_args()
    _, config = load_evaluation_config(args.config)
    run_image3(_evaluation_namespace(config))


if __name__ == "__main__":
    main()

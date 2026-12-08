from pathlib import Path
from datetime import datetime
import json
import random
from copy import deepcopy

import numpy as np
import torch
import argparse

from src.evaluation.evaluation_config import (
    load_evaluation_config,
    _build_table2_args,
    _evaluation_json_safe,
    _table2_run_specs,
    _build_cdp_args,
    _cdp_run_specs,
    validate_cdp_config
)

def _comparison_methods():
    if __package__:
        from . import comparison_act
    else:
        import comparison_act
    return comparison_act

def _set_random_seed(seed, device):
    r"""
    Set the random seeds used by the comparison pipeline.
    """
    
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Install matching CUDA PyTorch wheels or set "
            "execution.device to cpu in the evaluation YAML."
        )


    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _prepare_manifest_root(config_dict):
    output_root = Path(config_dict["paths"]["out_dir"]).expanduser()
    manifest_root = output_root / str(config_dict["experiments"]["name"])
    manifest_root.mkdir(parents=True, exist_ok=True)
    return manifest_root


def _write_run_record(manifest_root, gain, label, record):
    r"""
    Persist one run record under its gain-specific directory.
    """

    gain_dir = manifest_root / f"gain_{gain:g}"
    gain_dir.mkdir(parents=True, exist_ok=True)

    record_path = gain_dir / f"{label}.json"
    record_path.write_text(
        json.dumps(_evaluation_json_safe(record), indent=2),
        encoding="utf-8",
    )
    return record_path


def _write_summary(manifest_root, run_records):
    summary_path = manifest_root / "summary.json"
    summary_path.write_text(
        json.dumps(_evaluation_json_safe(run_records), indent=2),
        encoding="utf-8",
    )
    return summary_path

# ---- Define running function for table 2 ----
def _run_table2(config_path, dry_run=False):
    r"""
    Run the Table 2 deblurring comparison pipeline.
    """

    config_path, config_dict = load_evaluation_config(config_path)
    required_sections = {
        "experiments", "execution", "paths", "datasets", "training",
        "noise", "model", "MPnP", "Conventional", "IDBP",
    }
    missing_sections = sorted(required_sections.difference(config_dict))
    if missing_sections:
        raise KeyError(
            f"Missing required Table 2 YAML sections: {missing_sections}"
        )

    specs = list(_table2_run_specs(config_dict))
    print(f"Configuration: {config_path}")
    print("Evaluation table: Table 2 (deblurring)")
    print(f"Planned individual runs: {len(specs)}")
    for method, gain, label, _ in specs:
        print(f"  - gain={gain:g} | method={method} | run={label}")

    runs = [(*spec, _build_table2_args(config_dict, *spec)) for spec in specs]
    if dry_run:
        return specs

    comparison = _comparison_methods()
    _set_random_seed(int(config_dict["experiments"]["seed"]), config_dict["execution"]["device"])
    manifest_root = _prepare_manifest_root(config_dict)
    run_records = []

    for method, gain, label, overrides, args in runs:
        print(
            f"\n=== Table 2: {method} | gain={gain:g} | {label} ===",
            flush=True,
        )

        if method == "MADMM":
            result = comparison.run_comparison_ADMM(args)
        elif method == "IDBP":
            result = comparison.run_comparison_IDBP(args)
        elif method == "Conventional":
            result = comparison.run_comparison_conventional(args)
        else:
            raise ValueError(
                f"Unsupported Table 2 method in expanded run specification: {method}"
            )

        record = {
            "experiment": config_dict["experiments"]["name"],
            "table": "Table 2",
            "operation": config_dict["experiments"]["operation"],
            "method": method,
            "gain": gain,
            "run_label": label,
            "overrides": overrides,
            "result": _evaluation_json_safe(result),
            "completed_at": datetime.now().astimezone().isoformat(),
        }
        run_records.append(record)
        _write_run_record(manifest_root, gain, label, record)

    summary_path = _write_summary(manifest_root, run_records)
    print(f"Completed {len(run_records)} Table 2 runs. Summary: {summary_path}")
    return run_records


# ---- Define running function for table 3 ----
def _run_table3(config_path, dry_run=False):
    r"""
    Execute the SUBMITTED-paper Table 3 TERNARY mask-CDP comparisons.
    """

    config_path, config_dict = load_evaluation_config(config_path)
    ready_for_full_execution = validate_cdp_config(config_dict)

    specs = list(_cdp_run_specs(config_dict))
    print(f"Configuration: {config_path}")
    print("Evaluation table: Table 3 (CDP; submitted-paper ternary mask only)")
    print(f"Planned individual runs: {len(specs)}")
    for method, gain, label, overrides in specs:
        variant = overrides.get("denoise_init")
        suffix = (
            f" | denoise_init={variant}"
            if method == "AF" and variant is not None
            else ""
        )
        print(
            f"  - gain={gain:g} | method={method} | run={label}{suffix}"
        )

    runs = [(*spec, _build_cdp_args(config_dict, *spec)) for spec in specs]
    if dry_run:
        if not ready_for_full_execution:
            print(
                "NOTE: The CDP configuration is not yet ready for full execution. "
                "The validator identified missing AF settings; see its report. "
                "Dry-run expansion is still available."
            )
        return specs

    if not ready_for_full_execution:
        raise ValueError(
            "The Table 3 CDP configuration is incomplete for full execution. "
            "Fill in the AF parameters identified by validate_cdp_config(); "
            "the runner will not supply guessed defaults."
        )

    comparison = _comparison_methods()
    _set_random_seed(int(config_dict["experiments"]["seed"]), config_dict["execution"]["device"])
    manifest_root = _prepare_manifest_root(config_dict)
    run_records = []

    for method, gain, label, overrides, args in runs:
        print(
            f"\n=== Table 3: {method} | gain={gain:g} | {label} ===",
            flush=True,
        )

        if method == "MADMM":
            result = comparison.compare_MADMM(args)
        elif method == "AF":
            result = comparison.compare_AF(args)
        else:
            raise ValueError(
                f"Unsupported Table 3 method in expanded run specification: {method}"
            )

        record = {
            "experiment": config_dict["experiments"]["name"],
            "table": "Table 3",
            "operation": config_dict["experiments"]["operation"],
            "mask_type": config_dict["datasets"].get("mask_type"),
            "method": method,
            "gain": gain,
            "run_label": label,
            "overrides": overrides,
            "result": _evaluation_json_safe(result),
            "completed_at": datetime.now().astimezone().isoformat(),
        }
        run_records.append(record)
        _write_run_record(manifest_root, gain, label, record)

    summary_path = _write_summary(manifest_root, run_records)
    print(f"Completed {len(run_records)} Table 3 runs. Summary: {summary_path}")
    return run_records


def run_table_comparison(config_path, dry_run=False):
    r"""
    Select the comparison pipeline from the YAML sections.

    Table 2: Configs contain Conventional methods and IDBP.
    Table 3: CDP configurations contain an AF section.
    """
    
    _, config_dict = load_evaluation_config(config_path)

    if "AF" in config_dict:
        return _run_table3(config_path, dry_run=dry_run)

    if "Conventional" in config_dict and "IDBP" in config_dict:
        return _run_table2(config_path, dry_run=dry_run)

    raise KeyError(
        "Could not identify the evaluation table from the YAML. "
        "Expected Table 2 sections ('Conventional' and 'IDBP') or "
        "the Table 3 CDP section ('AF')."
    )


def main():
    r"""
    Command-line entry point for YAML-driven paper comparisons.
    """
    
    parser = argparse.ArgumentParser(
        description="Run paper comparison experiments from an evaluation YAML."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/evaluation/table2_deblurring.yaml"),
        help="Path to the evaluation YAML configuration.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List expanded experiment runs without executing them.",
    )
    cli_args = parser.parse_args()
    run_table_comparison(cli_args.config, dry_run=cli_args.dry_run)


if __name__ == "__main__":
    main()

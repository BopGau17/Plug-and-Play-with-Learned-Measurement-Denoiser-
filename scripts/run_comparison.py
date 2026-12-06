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
)
from comparison_act import (
    run_comparison_ADMM,
    run_comparison_IDBP,
    run_comparison_conventional,
)


def run_table_comparison(config_path, dry_run=False):
    r"""
    Execute the configured table comparison.
    """

    config_path, config_dict = load_evaluation_config(config_path)
    required_sections = {
        "experiments", "execution", "paths", "datasets", "training",
        "noise", "model", "MPnP", "Conventional", "IDBP",
    }
    missing_sections = sorted(required_sections.difference(config_dict))
    if missing_sections:
        raise KeyError(f"Missing required YAML sections: {missing_sections}")

    specs = list(_table2_run_specs(config_dict))
    print(f"Configuration: {config_path}")
    print(f"Planned individual runs: {len(specs)}")
    for method, gain, label, _ in specs:
        print(f"  - gain={gain:g} | method={method} | run={label}")
    if dry_run:
        return specs

    seed = int(config_dict["experiments"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    output_root = Path(config_dict["paths"]["out_dir"]).expanduser()
    manifest_root = output_root / str(config_dict["experiments"]["name"])
    manifest_root.mkdir(parents=True, exist_ok=True)

    run_records = []
    for method, gain, label, overrides in specs:
        args = _build_table2_args(
            config_dict, method=method, gain=gain,
            run_label=label, overrides=overrides,
        )

        print(
            f"\\n=== Running {method} | gain={gain:g} | {label} ===",
            flush=True,
        )

        if method == "MADMM":
            result = run_comparison_ADMM(args)
        elif method == "IDBP":
            result = run_comparison_IDBP(args)
        elif method == "Conventional":
            result = run_comparison_conventional(args)
        else:
            raise AssertionError("Method dispatch validation failed.")

        record = {
            "experiment": config_dict["experiments"]["name"],
            "operation": config_dict["experiments"]["operation"],
            "method": method,
            "gain": gain,
            "run_label": label,
            "overrides": overrides,
            "result": _evaluation_json_safe(result),
            "completed_at": datetime.now().astimezone().isoformat(),
        }
        run_records.append(record)

        gain_dir = manifest_root / f"gain_{gain:g}"
        gain_dir.mkdir(parents=True, exist_ok=True)
        record_path = gain_dir / f"{label}.json"
        record_path.write_text(
            json.dumps(_evaluation_json_safe(record), indent=2),
            encoding="utf-8",
        )

    summary_path = manifest_root / "summary.json"
    summary_path.write_text(
        json.dumps(_evaluation_json_safe(run_records), indent=2),
        encoding="utf-8",
    )
    print(f"Completed {len(run_records)} runs. Summary: {summary_path}")
    return run_records

def main():
    r"""
    Command-line entry point for YAML-driven comparisons.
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
        help="List the expanded experiment runs without executing them.",
    )
    cli_args = parser.parse_args()
    run_table_comparison(cli_args.config, dry_run=cli_args.dry_run)

if __name__ == "__main__":
    main()

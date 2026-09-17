#!/usr/bin/env python3
"""
run_scaled_bir.py
=================
Runner script for capacity-scaled Brain-Inspired Replay (B-IR) baselines.

This script configures and executes B-IR (van de Ven et al., Nature Communications 2020)
at capacity-matched parameter scales to compare directly against the 4MAS architecture:
- 35M parameters:  --fc-units 2900 --g-fc-uni 2900
- 70M parameters:  --fc-units 5000 --g-fc-uni 5000
- 140M parameters: --fc-units 7000 --g-fc-uni 7000

Usage:
    python run_scaled_bir.py --scale 35M --seed 12
    python run_scaled_bir.py --scale 70M --seeds 2,3,4,5,6
    python run_scaled_bir.py --scale 140M --seed 12 --iters 5000
"""

import argparse
import os
import sys
import subprocess

SCALE_CONFIGS = {
    "35M": {
        "fc_units": 2900,
        "g_fc_uni": 2900,
        "desc": "~35M parameter capacity-matched baseline"
    },
    "70M": {
        "fc_units": 5000,
        "g_fc_uni": 5000,
        "desc": "~70M parameter capacity-matched baseline"
    },
    "140M": {
        "fc_units": 7000,
        "g_fc_uni": 7000,
        "desc": "~140M parameter capacity-matched baseline"
    }
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run capacity-scaled Brain-Inspired Replay (B-IR) baselines."
    )
    parser.add_argument(
        "--scale", type=str, choices=["35M", "70M", "140M", "custom"], default="140M",
        help="Model capacity scale (35M, 70M, or 140M). Default: 140M"
    )
    parser.add_argument(
        "--fc-units", type=int, default=None,
        help="Custom hidden units for solver FC layers (overrides --scale if set)"
    )
    parser.add_argument(
        "--g-fc-uni", type=int, default=None,
        help="Custom hidden units for generator FC layers (overrides --scale if set)"
    )
    parser.add_argument(
        "--seed", type=int, default=12,
        help="Random seed for single run. Default: 12"
    )
    parser.add_argument(
        "--seeds", type=str, default=None,
        help="Comma-separated list of random seeds to run sequentially (e.g. '2,3,4,5,6')"
    )
    parser.add_argument(
        "--experiment", type=str, default="CIFAR100", choices=["CIFAR100", "splitMNIST", "splitFMNIST"],
        help="Dataset / benchmark protocol. Default: CIFAR100"
    )
    parser.add_argument(
        "--scenario", type=str, default="class", choices=["class", "task", "domain"],
        help="Continual learning scenario. Default: class"
    )
    parser.add_argument(
        "--iters", type=int, default=5000,
        help="Training iterations per task. Default: 5000"
    )
    parser.add_argument(
        "--results-dir", type=str, default=None,
        help="Directory to store evaluation results and metrics JSON"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print command without executing"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine FC units
    if args.fc_units is not None:
        fc_units = args.fc_units
        g_fc_uni = args.g_fc_uni if args.g_fc_uni is not None else args.fc_units
        scale_label = f"custom_{fc_units}"
    else:
        config = SCALE_CONFIGS[args.scale]
        fc_units = config["fc_units"]
        g_fc_uni = config["g_fc_uni"]
        scale_label = args.scale
        print(f"[B-IR Runner] Selected scale: {args.scale} ({config['desc']})")

    # Determine list of seeds
    if args.seeds is not None:
        seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        seed_list = [args.seed]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    main_cl_path = os.path.join(script_dir, "main_cl.py")

    for seed in seed_list:
        print(f"\n=======================================================")
        print(f"[B-IR Runner] Running B-IR ({scale_label}) - Seed {seed}")
        print(f"=======================================================")

        cmd = [
            sys.executable, "-u", main_cl_path,
            f"--experiment={args.experiment}",
            f"--scenario={args.scenario}",
            f"--iters={args.iters}",
            f"--seed={seed}",
            "--fc-units", str(fc_units),
            "--g-fc-uni", str(g_fc_uni),
            "--z-dim", "100",
            "--replay", "generative",
            "--hidden",
            "--prior", "GMM",
            "--per-class",
            "--feedback",
            "--dg-gates",
            "--dg-prop", "0.7",
            "--distill",
        ]

        if args.experiment == "CIFAR100":
            cmd.extend(["--pre-convE", "--freeze-convE"])

        if args.results_dir is not None:
            cmd.extend(["--results-dir", args.results_dir])

        print(f"Executing command:\n  {' '.join(cmd)}\n")

        if args.dry_run:
            print("[Dry run mode] Command skipped.")
            continue

        ret = subprocess.run(cmd, cwd=script_dir)
        if ret.returncode != 0:
            print(f"[Error] B-IR failed on seed {seed} with exit code {ret.returncode}")
            sys.exit(ret.returncode)

    print("\n[B-IR Runner] All requested runs completed successfully.")


if __name__ == "__main__":
    main()

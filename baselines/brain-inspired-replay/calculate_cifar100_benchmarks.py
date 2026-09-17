#!/usr/bin/env python3
import os
import sys
import numpy as np
import copy
import subprocess

# Ensure we can import from the current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import options
from param_stamp import get_param_stamp_from_args

def get_base_args(scenario="class", iters=5000):
    # Set indicator-dictionary for correctly retrieving / checking input options
    kwargs = {'single_task': False, 'only_MNIST': False, 'generative': True, 'compare_code': 'all'}
    # Define input options
    parser = options.define_args(filename="_compare_CIFAR100",
                                 description='Compare performance of continual learning strategies on different '
                                             'scenarios of split CIFAR-100.')
    parser = options.add_general_options(parser, **kwargs)
    parser = options.add_eval_options(parser, **kwargs)
    parser = options.add_task_options(parser, **kwargs)
    parser = options.add_model_options(parser, **kwargs)
    parser = options.add_train_options(parser, **kwargs)
    parser = options.add_replay_options(parser, **kwargs)
    parser = options.add_bir_options(parser, **kwargs)
    parser = options.add_allocation_options(parser, **kwargs)
    
    # Parse empty list to get defaults
    args = parser.parse_args([])
    
    # Override defaults for CIFAR-100 class scenario
    args.experiment = "CIFAR100"
    args.scenario = scenario
    args.iters = iters
    options.set_defaults(args, **kwargs)
    
    # Set baseline base values
    args.pre_convE = True
    args.xdg_prop = 0.0
    args.xdg = False
    
    return args

def get_method_args(base_args, method_name):
    args = copy.deepcopy(base_args)
    
    # Store gating proportion
    gating_prop = args.dg_prop
    args.dg_prop = 0
    
    # Baseline defaults
    args.replay = "none"
    args.distill = False
    args.feedback = False
    args.hidden = False
    args.ewc = False
    args.online = False
    args.si = False
    args.freeze_convE = False
    
    if method_name == "Joint":
        args.replay = "offline"
    elif method_name == "None":
        args.replay = "none"
    elif method_name == "LwF":
        args.replay = "current"
        args.distill = True
    elif method_name == "SI":
        args.si = True
    elif method_name == "EWC":
        args.ewc = True
    elif method_name == "GR":
        args.replay = "generative"
        args.prior = "standard"
        args.per_class = False
        args.n_modes = 1
        args.feedback = False
        args.distill = False
    elif method_name == "BI-R":
        args.replay = "generative"
        args.freeze_convE = True
        args.hidden = True
        args.prior = "GMM"
        args.per_class = True
        args.feedback = True
        args.dg_gates = True
        args.dg_prop = gating_prop
        args.distill = True
    elif method_name == "BI-R + SI":
        if args.scenario == "class":
            args.replay = "generative"
            args.si = True
            args.dg_prop = args.dg_si_prop
            args.si_c = args.dg_c
            args.freeze_convE = True
            args.hidden = True
            args.prior = "GMM"
            args.per_class = True
            args.feedback = True
            args.dg_gates = True
            args.distill = True
        else:
            return None
    else:
        raise ValueError(f"Unknown method {method_name}")
        
    return args

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Calculate Split-CIFAR-100 benchmark statistics.")
    parser.add_argument("--scenario", type=str, default="class", choices=["class", "task"], help="Scenario to evaluate")
    parser.add_argument("--iters", type=int, default=5000, help="Number of iterations")
    parser.add_argument("--seeds", type=str, default="12,13,14,15,16,17,18,19,20,21", help="Seeds to evaluate (comma separated)")
    parser.add_argument("--run-missing", action="store_true", help="Run missing seed/method combinations")
    args_cli = parser.parse_args()
    
    seeds = [int(s) for s in args_cli.seeds.split(",")]
    methods = ["Joint", "None", "LwF", "SI", "EWC", "GR", "BI-R"]
    if args_cli.scenario == "class":
        methods.append("BI-R + SI")
        
    base_args = get_base_args(scenario=args_cli.scenario, iters=args_cli.iters)
    
    results = {m: {} for m in methods}
    missing = []
    
    print(f"Checking Split-CIFAR-100 benchmarks ({args_cli.scenario}-IL, iters={args_cli.iters}) for seeds {seeds}...\n")
    
    for method in methods:
        method_args = get_method_args(base_args, method)
        if method_args is None:
            continue
        for seed in seeds:
            method_args.seed = seed
            param_stamp = get_param_stamp_from_args(method_args)
            file_path = os.path.join(base_args.r_dir, f"acc-{param_stamp}.txt")
            
            if os.path.exists(file_path):
                try:
                    with open(file_path, "r") as f:
                        acc = float(f.readline().strip())
                    results[method][seed] = {"acc": acc}
                    
                    # Try to load dict to compute forgetting and BWT
                    dict_path = os.path.join(base_args.r_dir, f"dict-{param_stamp}")
                    if os.path.exists(dict_path + ".pkl"):
                        import pickle
                        with open(dict_path + ".pkl", "rb") as f:
                            progress_dict = pickle.load(f)
                        if "all_tasks" in progress_dict:
                            all_tasks = progress_dict["all_tasks"]
                            n_tasks = len(all_tasks)
                            
                            # Calculate forgetting
                            forgetting_list = []
                            for i in range(n_tasks - 1):
                                peak = max(all_tasks[i][i:n_tasks-1])
                                final = all_tasks[i][n_tasks-1]
                                forgetting_list.append(peak - final)
                            avg_forgetting = np.mean(forgetting_list) if forgetting_list else 0.0
                            
                            # Calculate BWT
                            bwt_list = []
                            for i in range(n_tasks - 1):
                                initial = all_tasks[i][i]
                                final = all_tasks[i][n_tasks-1]
                                bwt_list.append(final - initial)
                            avg_bwt = np.mean(bwt_list) if bwt_list else 0.0
                            
                            results[method][seed]["forgetting"] = avg_forgetting
                            results[method][seed]["bwt"] = avg_bwt
                except Exception as e:
                    print(f"Error reading {file_path}: {e}")
                    missing.append((method, seed))
            else:
                missing.append((method, seed))
                
    # Print summary of found/missing
    print("Run Status:")
    for method in methods:
        found_seeds = sorted([s for s in results[method] if "acc" in results[method][s]])
        print(f"  {method:12s}: {len(found_seeds)}/{len(seeds)} seeds completed. {found_seeds}")
        
    if missing:
        print(f"\nMissing {len(missing)} combinations.")
        if args_cli.run_missing:
            print("\nStarting execution of missing runs...")
            # We can run compare_CIFAR100.py for each missing seed to fill them in
            # Or run main_cl.py commands directly. Let's run via compare_CIFAR100.py
            # as it configures methods correctly.
            missing_seeds = sorted(list(set([seed for _, seed in missing])))
            for seed in missing_seeds:
                print(f"\n>>> Running compare_CIFAR100.py for seed {seed}...")
                cmd = [
                    sys.executable,
                    "compare_CIFAR100.py",
                    f"--scenario={args_cli.scenario}",
                    f"--seed={seed}",
                    "--n-seeds=1",
                    f"--iters={args_cli.iters}"
                ]
                try:
                    subprocess.run(cmd, check=True)
                except subprocess.CalledProcessError as e:
                    print(f"Error running seed {seed}: {e}")
                    sys.exit(1)
            # Re-read after running
            print("\nRe-checking results...")
            return main()
        else:
            print("Run with --run-missing to compute them automatically.")
            
    # Calculate statistics
    print("\n" + "="*95)
    print(f"STATS SUMMARY (iters={args_cli.iters}, scenario={args_cli.scenario})")
    print("-"*95)
    print(f"{'Method':20s} | {'Mean Acc (%)':12s} | {'Forgetting (%)':14s} | {'BWT (%)':12s} | {'N Seeds':8s}")
    print("-"*95)
    
    latex_lines = []
    
    for method in methods:
        acc_list = [results[method][s]["acc"] for s in results[method] if "acc" in results[method][s]]
        forgetting_list = [results[method][s]["forgetting"] for s in results[method] if "forgetting" in results[method][s]]
        bwt_list = [results[method][s]["bwt"] for s in results[method] if "bwt" in results[method][s]]
        
        if not acc_list:
            print(f"{method:20s} | {'N/A':12s} | {'N/A':14s} | {'N/A':12s} | {0:8d}")
            continue
            
        n = len(acc_list)
        
        def get_stats(vals):
            if not vals: return "-", "-"
            mean_val = np.mean(vals) * 100
            if len(vals) > 1:
                sem_val = (np.std(vals, ddof=1) / np.sqrt(len(vals))) * 100
                return f"{mean_val:.2f} ± {sem_val:.2f}", f"${mean_val:.1f} \\pm {sem_val:.1f}$"
            else:
                return f"{mean_val:.2f}", f"${mean_val:.1f}$"
                
        acc_str, acc_latex = get_stats(acc_list)
        forg_str, forg_latex = get_stats(forgetting_list)
        bwt_str, bwt_latex = get_stats(bwt_list)
        
        print(f"{method:20s} | {acc_str:12s} | {forg_str:14s} | {bwt_str:12s} | {n:8d}")
        latex_lines.append(f" & {method:20s} & {acc_latex:15s} & {forg_latex:15s} & {bwt_latex:15s} & 0.0 & - \\\\")
        
    print("="*95)
    
    print("\nLaTeX table snippets (for manuscript chapters/experiments.tex):")
    for line in latex_lines:
        print(line)

if __name__ == "__main__":
    main()

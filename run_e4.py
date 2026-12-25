"""Run Experiment 4: Adaptive User Behavior — memory-efficient version.

Saves results incrementally to avoid OOM. Each run's results are appended
to CSV files immediately, so progress is not lost on interruption.
"""
import os
import sys
import time
import csv
import numpy as np
import pandas as pd
import gc

from src.config import SimulationConfig
from src.engine.user_control import UserControlEngine
from src.experiments.adaptive_users import AdaptiveUserEngine
from src.experiments.weight_distributions import (
    platform_default, uniform_random, quality_biased,
)
from src.analysis.user_control_metrics import compute_user_control_metrics
from src.analysis.ground_truth import compute_meritocracy_ratio

# Force line buffering
sys.stdout.reconfigure(line_buffering=True)

# ---------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------
N_TIMESTEPS = 100
SEEDS = list(range(42, 47))       # 5 seeds
LR_SWEEP = [0.01, 0.02, 0.05, 0.10, 0.20]
EVAL_INTERVAL = 10
OUTPUT_DIR = "output/data"

SYS_CSV = os.path.join(OUTPUT_DIR, "experiment_4_system_metrics.csv")
WH_CSV = os.path.join(OUTPUT_DIR, "experiment_4_weight_history.csv")

sys_header_written = False
wh_header_written = False


def append_csv(path, rows, write_header=False):
    """Append rows (list of dicts) to a CSV file."""
    if not rows:
        return
    mode = "w" if write_header else "a"
    with open(path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def run_single(config_name, seed, lr, weight_gen, is_baseline):
    """Run a single simulation and return (sys_rows, wh_rows)."""
    sim_config = SimulationConfig(
        random_seed=seed,
        n_timesteps=N_TIMESTEPS,
        experiment_name=f"e4_{config_name}_s{seed}",
    )

    if is_baseline:
        engine = UserControlEngine(sim_config, user_weight_generator=weight_gen)
        collector = engine.run()
        weight_history = []
    else:
        engine = AdaptiveUserEngine(
            sim_config, user_weight_generator=weight_gen,
            learning_rate=lr,
        )
        collector = engine.run()
        weight_history = engine.weight_history

    df = collector.to_dataframe()

    eval_ts = list(range(0, N_TIMESTEPS, EVAL_INTERVAL))
    if (N_TIMESTEPS - 1) not in eval_ts:
        eval_ts.append(N_TIMESTEPS - 1)

    sys_rows = []
    for t in eval_ts:
        metrics = compute_user_control_metrics(df, t)
        mr = compute_meritocracy_ratio(df, t)
        row = {
            "config": config_name, "seed": seed, "timestep": t,
            "learning_rate": lr if not is_baseline else 0.0,
            "meritocracy_ratio": mr,
        }
        row.update(metrics)
        sys_rows.append(row)

    wh_rows = []
    for snap in weight_history:
        snap_row = dict(snap)
        snap_row["config"] = config_name
        snap_row["seed"] = seed
        snap_row["learning_rate"] = lr
        wh_rows.append(snap_row)

    # Explicitly free memory
    del df, collector, engine
    gc.collect()

    return sys_rows, wh_rows


def main():
    global sys_header_written, wh_header_written

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Build run list
    runs = []
    for s in SEEDS:
        runs.append(("A_default_start", s, 0.05, platform_default, False))
    for s in SEEDS:
        runs.append(("B_random_start", s, 0.05, uniform_random, False))
    for lr in LR_SWEEP:
        for s in SEEDS:
            runs.append((f"C_lr_{lr:.2f}", s, lr, platform_default, False))
    for s in SEEDS:
        runs.append(("D_baseline_default", s, 0.0, platform_default, True))
    for s in SEEDS:
        runs.append(("D_baseline_quality_biased", s, 0.0, quality_biased, True))

    total = len(runs)
    print(f"EXPERIMENT 4: {total} runs x {N_TIMESTEPS} timesteps")

    # Check for already-completed runs (resume support)
    completed = set()
    if os.path.exists(SYS_CSV):
        try:
            existing = pd.read_csv(SYS_CSV)
            for _, row in existing.drop_duplicates(subset=["config", "seed"]).iterrows():
                completed.add((row["config"], int(row["seed"])))
            print(f"  Resuming: {len(completed)} runs already completed")
            sys_header_written = True
        except Exception:
            pass
    if os.path.exists(WH_CSV):
        wh_header_written = True

    start = time.time()
    run_count = 0
    skip_count = 0

    for i, (cname, seed, lr, wgen, is_bl) in enumerate(runs):
        if (cname, seed) in completed:
            skip_count += 1
            continue

        run_count += 1
        t0 = time.time()
        sys_rows, wh_rows = run_single(cname, seed, lr, wgen, is_bl)
        dt = time.time() - t0

        # Write immediately
        append_csv(SYS_CSV, sys_rows, write_header=not sys_header_written)
        sys_header_written = True

        if wh_rows:
            append_csv(WH_CSV, wh_rows, write_header=not wh_header_written)
            wh_header_written = True

        elapsed = time.time() - start
        remaining = total - i - 1 - skip_count
        rate = run_count / elapsed if elapsed > 0 else 1
        eta = remaining / rate if rate > 0 else 0
        print(f"  [{i+1}/{total}] {cname} s={seed} ({dt:.0f}s) | {elapsed:.0f}s, ETA {eta:.0f}s")

    elapsed = time.time() - start
    print(f"\nAll runs complete: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Runs executed: {run_count}, Skipped: {skip_count}")

    # ---- Convergence + summary ----
    sys_df = pd.read_csv(SYS_CSV)
    wh_df = pd.read_csv(WH_CSV) if os.path.exists(WH_CSV) else pd.DataFrame()

    # Convergence
    from src.experiments.run_e4_adaptive import compute_convergence
    if len(wh_df) > 0:
        conv_df = compute_convergence(wh_df)
        conv_df.to_csv(os.path.join(OUTPUT_DIR, "experiment_4_convergence.csv"), index=False)
        print("\nCONVERGENCE:")
        print(conv_df.to_string(index=False))
    else:
        conv_df = pd.DataFrame()

    # Final metrics summary
    max_t = sys_df["timestep"].max()
    final = sys_df[sys_df["timestep"] == max_t]
    print("\nFINAL METRICS (last timestep, mean across seeds):")
    summary = final.groupby("config").agg(
        spearman_rho=("spearman_rho", "mean"),
        mr=("meritocracy_ratio", "mean"),
        gini=("gini_engagement", "mean"),
        eng=("total_engagement", "mean"),
        ecs=("effective_catalog_size", "mean"),
    ).round(4)
    print(summary.to_string())

    return sys_df, wh_df, conv_df


if __name__ == "__main__":
    sys_df, wh_df, conv_df = main()

    # Generate figures
    print("\nGenerating figures...")
    from src.visualization.adaptive_figures import generate_all_e4_figures
    generate_all_e4_figures(sys_df, wh_df, conv_df)
    print("Done!")

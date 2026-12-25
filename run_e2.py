"""Runner script for Experiment 2: User Archetypes."""
import sys
import time

sys.stdout.reconfigure(line_buffering=True)

from src.experiments.run_e2_archetypes import run_experiment_2

print("=" * 70)
print("EXPERIMENT 2: RESEARCH-INFORMED USER ARCHETYPES (20 seeds)")
print("=" * 70)

start = time.time()
system_df, archetype_df = run_experiment_2(
    seeds=list(range(42, 62)),
    n_timesteps=100,
    n_users=2000,
    n_creators=200,
)
elapsed = time.time() - start

print(f"\nTotal time: {elapsed:.1f}s")
print("=" * 70)

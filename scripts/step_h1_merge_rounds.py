#!/usr/bin/env python3
"""
Step H.1 — Multi-round trajectory sampling + merge.
=====================================================
Runs eval multiple times with traj=3 (different seeds), saves per-round
predictions, then merges them to compute minADE over more samples.

This avoids OOM because each round is an independent process.

Usage:
    # Step 1: Run rounds on different GPUs (or sequentially)
    python step_h1_eval_round.py --seed 42 --output eval_round_0.npz ...
    python step_h1_eval_round.py --seed 123 --output eval_round_1.npz ...

    # Step 2: Merge
    python step_h1_merge_rounds.py \
        --rounds eval_round_0.npz eval_round_1.npz eval_round_2.npz \
        --tag "traj=9 (3x3)"
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from step_c_eval_metrics import compute_all_metrics


def main():
    parser = argparse.ArgumentParser(description="Merge multi-round predictions")
    parser.add_argument("--rounds", nargs="+", required=True,
                        help="List of .npz files from step_h1_eval_round.py")
    parser.add_argument("--tag", type=str, default="Merged")
    parser.add_argument("--output", type=str, default="eval_h1_merged.json")
    args = parser.parse_args()

    round_data = []
    for path in args.rounds:
        d = np.load(path, allow_pickle=True)
        round_data.append(d)
        print(f"Loaded {path}: {d['preds'].shape}")

    n_samples = round_data[0]["preds"].shape[0]
    for rd in round_data:
        assert rd["preds"].shape[0] == n_samples, "All rounds must have same number of samples"

    # preds shape per round: (N, num_traj=3, T, 3)
    # Concatenate along traj dimension → (N, num_traj*n_rounds, T, 3)
    all_preds = np.concatenate([rd["preds"] for rd in round_data], axis=1)
    all_gts = round_data[0]["gts"]  # same across rounds
    all_tokens = round_data[0]["tokens"]
    all_tags_list = round_data[0]["tags_list"]  # per-sample scenario tags

    total_traj = all_preds.shape[1]
    print(f"\nMerged: {n_samples} samples x {total_traj} trajectories")

    # Compute metrics for each subset
    subset_preds = defaultdict(list)
    subset_gts = defaultdict(list)

    for i in range(n_samples):
        tags = all_tags_list[i]
        if isinstance(tags, np.ndarray):
            tags = tags.tolist()
        for tag in tags:
            subset_preds[tag].append(all_preds[i])
            subset_gts[tag].append(all_gts[i])

    results = {}
    for subset_name in sorted(subset_preds.keys()):
        preds = np.stack(subset_preds[subset_name])
        gts = np.stack(subset_gts[subset_name])
        metrics = compute_all_metrics(preds, gts)
        metrics["count"] = len(preds)
        results[subset_name] = metrics

    # Summary table
    print(f"\n{'='*80}")
    print(f"  SUMMARY: {args.tag} ({total_traj} trajectories)")
    print(f"{'='*80}")
    print(f"{'Subset':<22} {'N':>5} {'ADE_1s':>8} {'ADE_3s':>8} {'ADE_full':>9} {'FDE_3s':>8} {'jerk':>8}")
    print(f"{'-'*22} {'-'*5} {'-'*8} {'-'*8} {'-'*9} {'-'*8} {'-'*8}")
    for name in sorted(results.keys()):
        m = results[name]
        print(f"{name:<22} {m['count']:>5} "
              f"{m.get('minADE_1s', float('nan')):>8.3f} "
              f"{m.get('minADE_3s', float('nan')):>8.3f} "
              f"{m.get('minADE_full', float('nan')):>9.3f} "
              f"{m.get('minFDE_3s', float('nan')):>8.3f} "
              f"{m.get('jerk_longitudinal_rms', float('nan')):>8.3f}")

    with open(args.output, "w") as f:
        json.dump({
            "tag": args.tag,
            "total_traj_samples": int(total_traj),
            "n_rounds": len(args.rounds),
            "total_samples": int(n_samples),
            "subsets": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()},
        }, f, indent=2)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()

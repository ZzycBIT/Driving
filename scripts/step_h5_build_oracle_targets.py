#!/usr/bin/env python3
"""
Step H.5 — Build oracle single-trajectory targets from multi-trajectory predictions.

Given one or more evaluation npz files saved by step_d_eval_subsets.py (--save_npz),
this script concatenates all trajectories per sample and selects the oracle trajectory
(min ADE_full to GT) as a distilled target for Phase A training.

Input npz expected keys:
  - preds: (N, K, T, 3)
  - gts: (N, T, 3)
  - tokens: (N,)

Output npz keys:
  - tokens: (N,)
  - oracle_xyz: (N, T, 3)
  - oracle_idx: (N,) index in concatenated trajectory set
  - oracle_ade_full: (N,)
"""

import argparse
import json
from pathlib import Path

import numpy as np


def _load_round(path: str):
    d = np.load(path, allow_pickle=True)
    for key in ("preds", "gts", "tokens"):
        if key not in d:
            raise ValueError(f"{path} missing key: {key}")
    preds = d["preds"]
    gts = d["gts"]
    tokens = d["tokens"]
    if preds.ndim != 4:
        raise ValueError(f"{path} preds must be (N,K,T,3), got {preds.shape}")
    if gts.ndim != 3:
        raise ValueError(f"{path} gts must be (N,T,3), got {gts.shape}")
    return preds, gts, tokens


def _ade_full(preds: np.ndarray, gts: np.ndarray) -> np.ndarray:
    # preds: (N, K, T, 3), gts: (N, T, 3)
    diff = preds - gts[:, None, :, :]
    l2 = np.linalg.norm(diff[..., :2], axis=-1)  # xy ADE
    return l2.mean(axis=-1)  # (N, K)


def main():
    parser = argparse.ArgumentParser(description="Build oracle targets for Phase A")
    parser.add_argument("--rounds", nargs="+", required=True,
                        help="One or more npz files from step_d_eval_subsets.py --save_npz")
    parser.add_argument("--output_npz", type=str, required=True,
                        help="Output oracle target npz path")
    parser.add_argument("--report_json", type=str, default=None,
                        help="Optional report json path")
    args = parser.parse_args()

    rounds = []
    for p in args.rounds:
        preds, gts, tokens = _load_round(p)
        rounds.append((preds, gts, tokens, p))
        print(f"Loaded {p}: preds={preds.shape}")

    ref_preds, ref_gts, ref_tokens, _ = rounds[0]
    n = ref_preds.shape[0]

    for preds, gts, tokens, p in rounds[1:]:
        if preds.shape[0] != n:
            raise ValueError(f"Sample count mismatch in {p}")
        if gts.shape != ref_gts.shape:
            raise ValueError(f"GT shape mismatch in {p}: {gts.shape} vs {ref_gts.shape}")
        if len(tokens) != len(ref_tokens):
            raise ValueError(f"Token length mismatch in {p}")
        if not np.array_equal(tokens, ref_tokens):
            raise ValueError(f"Token order mismatch in {p}")

    all_preds = np.concatenate([r[0] for r in rounds], axis=1)  # (N, K_total, T, 3)
    ade = _ade_full(all_preds, ref_gts)  # (N, K_total)
    best_idx = ade.argmin(axis=1)
    best_ade = ade[np.arange(n), best_idx]
    oracle_xyz = all_preds[np.arange(n), best_idx]

    out_path = Path(args.output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        tokens=ref_tokens,
        oracle_xyz=oracle_xyz.astype(np.float32),
        oracle_idx=best_idx.astype(np.int32),
        oracle_ade_full=best_ade.astype(np.float32),
    )
    print(f"Saved oracle targets: {out_path}")

    report = {
        "rounds": args.rounds,
        "n_samples": int(n),
        "k_total": int(all_preds.shape[1]),
        "oracle_ade_full_mean": float(best_ade.mean()),
        "oracle_ade_full_median": float(np.median(best_ade)),
        "oracle_ade_full_p90": float(np.quantile(best_ade, 0.9)),
    }
    print(json.dumps(report, indent=2))

    if args.report_json:
        rpath = Path(args.report_json)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(report, indent=2))
        print(f"Saved report: {rpath}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step I — Trajectory post-processing (CV prior + QP smoothing).

Applies lightweight geometric post-processing to predicted trajectories to improve
long-horizon stability and reduce full-horizon ADE:
  1) Constant-velocity (CV) prior blending at far horizon
  2) Quadratic smoothing with 2nd/3rd-order finite-difference penalties

Input npz should come from step_d_eval_subsets.py --save_npz and include:
  - preds: (N, K, T, 3)
  - gts: (N, T, 3)
  - tokens: (N,)
  - tags_list: (N,) object[list[str]] (optional)
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from step_c_eval_metrics import compute_all_metrics


def _build_diff_matrix(T: int, order: int) -> np.ndarray:
    if order == 2:
        m = T - 2
        D = np.zeros((m, T), dtype=np.float64)
        for i in range(m):
            D[i, i] = 1.0
            D[i, i + 1] = -2.0
            D[i, i + 2] = 1.0
        return D
    if order == 3:
        m = T - 3
        D = np.zeros((m, T), dtype=np.float64)
        for i in range(m):
            D[i, i] = -1.0
            D[i, i + 1] = 3.0
            D[i, i + 2] = -3.0
            D[i, i + 3] = 1.0
        return D
    raise ValueError(f"Unsupported order: {order}")


def _build_solver_matrix(T: int, lambda2: float, lambda3: float) -> np.ndarray:
    I = np.eye(T, dtype=np.float64)
    A = I.copy()
    if lambda2 > 0:
        D2 = _build_diff_matrix(T, 2)
        A += lambda2 * (D2.T @ D2)
    if lambda3 > 0:
        D3 = _build_diff_matrix(T, 3)
        A += lambda3 * (D3.T @ D3)
    return np.linalg.inv(A)


def _cv_blend_xy(xy: np.ndarray, dt: float, start_step: int, w_max: float) -> np.ndarray:
    """Blend trajectory with constant-velocity prior at far horizon.

    xy: (T, 2)
    """
    T = xy.shape[0]
    if T < 3 or w_max <= 0:
        return xy

    # Estimate initial velocity from first two increments
    v0 = (xy[2] - xy[0]) / (2.0 * dt)
    p0 = xy[0]

    t = np.arange(T, dtype=np.float64) * dt
    cv = p0[None, :] + t[:, None] * v0[None, :]

    w = np.zeros((T,), dtype=np.float64)
    if start_step < T - 1:
        denom = max((T - 1 - start_step), 1)
        ramp = (np.arange(T) - start_step) / denom
        ramp = np.clip(ramp, 0.0, 1.0)
        w = w_max * ramp

    out = (1.0 - w[:, None]) * xy + w[:, None] * cv
    return out


def postprocess_preds(
    preds: np.ndarray,
    dt: float,
    cv_start_s: float,
    cv_wmax: float,
    lambda2: float,
    lambda3: float,
) -> np.ndarray:
    """Postprocess predictions.

    preds: (N, K, T, 3)
    returns: (N, K, T, 3)
    """
    N, K, T, C = preds.shape
    assert C >= 2, f"Expected XY at least, got C={C}"

    cv_start_step = int(round(cv_start_s / dt))
    A_inv = _build_solver_matrix(T, lambda2=lambda2, lambda3=lambda3)

    out = preds.copy().astype(np.float64)
    for i in range(N):
        for k in range(K):
            xy = out[i, k, :, :2]
            xy = _cv_blend_xy(xy, dt=dt, start_step=cv_start_step, w_max=cv_wmax)
            # Solve two independent 1D smoothers
            x_s = A_inv @ xy[:, 0]
            y_s = A_inv @ xy[:, 1]
            out[i, k, :, 0] = x_s
            out[i, k, :, 1] = y_s
    return out.astype(np.float32)


def _compute_subset_metrics(preds: np.ndarray, gts: np.ndarray, tags_list) -> dict:
    subset_preds = defaultdict(list)
    subset_gts = defaultdict(list)

    if tags_list is None:
        tags_list = ["all"] * len(preds)

    for i in range(len(preds)):
        tags = tags_list[i]
        if isinstance(tags, np.ndarray):
            tags = tags.tolist()
        if isinstance(tags, str):
            tags = [tags]
        if not tags:
            tags = ["all"]
        if "all" not in tags:
            tags = ["all"] + tags

        for tag in tags:
            subset_preds[tag].append(preds[i])
            subset_gts[tag].append(gts[i])

    results = {}
    for name in sorted(subset_preds.keys()):
        p = np.stack(subset_preds[name])
        g = np.stack(subset_gts[name])
        m = compute_all_metrics(p, g)
        m["count"] = len(p)
        results[name] = m
    return results


def _print_summary(results: dict, title: str):
    print(f"\n{'='*80}")
    print(f"  SUMMARY: {title}")
    print(f"{'='*80}")
    print(f"{'Subset':<22} {'N':>5} {'ADE_1s':>8} {'ADE_3s':>8} {'ADE_full':>9} {'FDE_3s':>8} {'jerk':>8}")
    print(f"{'-'*22} {'-'*5} {'-'*8} {'-'*8} {'-'*9} {'-'*8} {'-'*8}")
    for name in sorted(results.keys()):
        m = results[name]
        print(
            f"{name:<22} {m['count']:>5} "
            f"{m.get('minADE_1s', float('nan')):>8.3f} "
            f"{m.get('minADE_3s', float('nan')):>8.3f} "
            f"{m.get('minADE_full', float('nan')):>9.3f} "
            f"{m.get('minFDE_3s', float('nan')):>8.3f} "
            f"{m.get('jerk_longitudinal_rms', float('nan')):>8.3f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Step I post-processing")
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--output_npz", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--cv_start_s", type=float, default=1.0,
                        help="Start CV blend after this horizon")
    parser.add_argument("--cv_wmax", type=float, default=0.35,
                        help="Max CV blend weight at last step")
    parser.add_argument("--lambda2", type=float, default=1.0,
                        help="2nd-order smoothness weight")
    parser.add_argument("--lambda3", type=float, default=0.2,
                        help="3rd-order smoothness weight")
    parser.add_argument("--tag", type=str, default="step_i_post")
    args = parser.parse_args()

    d = np.load(args.input_npz, allow_pickle=True)
    preds = d["preds"]
    gts = d["gts"]
    tokens = d["tokens"]
    tags_list = d["tags_list"] if "tags_list" in d else None

    before = _compute_subset_metrics(preds, gts, tags_list)
    post_preds = postprocess_preds(
        preds,
        dt=args.dt,
        cv_start_s=args.cv_start_s,
        cv_wmax=args.cv_wmax,
        lambda2=args.lambda2,
        lambda3=args.lambda3,
    )
    after = _compute_subset_metrics(post_preds, gts, tags_list)

    _print_summary(before, f"{args.tag} (before)")
    _print_summary(after, f"{args.tag} (after)")

    out_npz = Path(args.output_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        preds=post_preds,
        gts=gts,
        tokens=tokens,
        tags_list=tags_list if tags_list is not None else np.array([], dtype=object),
    )

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "tag": args.tag,
        "params": {
            "dt": args.dt,
            "cv_start_s": args.cv_start_s,
            "cv_wmax": args.cv_wmax,
            "lambda2": args.lambda2,
            "lambda3": args.lambda3,
        },
        "before": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in before.items()},
        "after": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in after.items()},
    }
    out_json.write_text(json.dumps(report, indent=2))

    print(f"\nSaved postprocessed npz: {out_npz}")
    print(f"Saved report json: {out_json}")


if __name__ == "__main__":
    main()

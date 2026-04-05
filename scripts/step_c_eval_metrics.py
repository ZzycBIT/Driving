#!/usr/bin/env python3
"""
Step C — Unified Evaluation Metrics for Alpamayo-R1
=====================================================
Computes trajectory prediction metrics from saved prediction files or
can be imported as a library for inline evaluation during training.

Metrics:
    Accuracy: minADE / minFDE @ 1s, 3s, 6s (6.4s)
    Safety:   acceleration out-of-bounds rate, curvature out-of-bounds rate
    Comfort:  lateral acceleration RMS, longitudinal jerk RMS, curvature rate RMS

Usage (standalone):
    python step_c_eval_metrics.py \
        --predictions predictions.pt \
        --output eval_report.json

Usage (library):
    from step_c_eval_metrics import compute_all_metrics
    report = compute_all_metrics(pred_xyz, gt_xyz, pred_actions, dt=0.1)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


# ═══════════════════════════════════════════════════════════════════════
#  Core metric functions
# ═══════════════════════════════════════════════════════════════════════


def compute_ade_fde(
    pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    dt: float = 0.1,
    horizons_s: list[float] | None = None,
) -> dict[str, float]:
    """Compute minADE and minFDE at multiple time horizons.

    Args:
        pred_xyz: (B, num_samples, T, 2or3) predicted positions
        gt_xyz:   (B, T, 2or3) ground truth positions
        dt:       time step in seconds
        horizons_s: evaluation horizons in seconds (default: [1, 3, 6.4])

    Returns:
        dict with keys like "minADE_1s", "minFDE_3s", etc.
    """
    if horizons_s is None:
        horizons_s = [1.0, 3.0, 6.4]

    pred = pred_xyz[..., :2]  # (B, S, T, 2)
    gt = gt_xyz[..., :2]  # (B, T, 2)

    if gt.ndim == 2:
        gt = gt[np.newaxis, :]
    if pred.ndim == 3:
        pred = pred[:, np.newaxis, :, :]

    B, S, T, _ = pred.shape
    gt_exp = gt[:, np.newaxis, :, :]  # (B, 1, T, 2)

    # Per-step displacement error
    disp = np.linalg.norm(pred - gt_exp, axis=-1)  # (B, S, T)

    results = {}
    for h in horizons_s:
        t_end = min(int(h / dt), T)
        if t_end == 0:
            continue
        tag = f"{h:.0f}s" if h == int(h) else f"{h}s"

        # ADE: mean over time steps [0, t_end)
        ade_per_sample = disp[:, :, :t_end].mean(axis=-1)  # (B, S)
        min_ade = ade_per_sample.min(axis=-1).mean()  # scalar

        # FDE: displacement at step t_end - 1
        fde_per_sample = disp[:, :, t_end - 1]  # (B, S)
        min_fde = fde_per_sample.min(axis=-1).mean()

        results[f"minADE_{tag}"] = float(min_ade)
        results[f"minFDE_{tag}"] = float(min_fde)

    # Full trajectory minADE
    full_ade = disp.mean(axis=-1).min(axis=-1).mean()
    results["minADE_full"] = float(full_ade)

    return results


def compute_safety_metrics(
    pred_actions: np.ndarray,
    accel_bounds: tuple[float, float] = (-9.8, 9.8),
    curvature_bounds: tuple[float, float] = (-0.2, 0.2),
) -> dict[str, float]:
    """Compute safety proxy metrics from predicted actions.

    Args:
        pred_actions: (B, [S,] T, 2) — channel 0: acceleration, channel 1: curvature
        accel_bounds: (min, max) acceleration bounds in m/s²
        curvature_bounds: (min, max) curvature bounds in rad/m

    Returns:
        dict with out-of-bounds rates
    """
    if pred_actions.ndim == 3:
        pred_actions = pred_actions[:, np.newaxis, :, :]

    accel = pred_actions[..., 0]  # (B, S, T)
    kappa = pred_actions[..., 1]  # (B, S, T)

    accel_oob = np.logical_or(accel < accel_bounds[0], accel > accel_bounds[1]).mean()
    kappa_oob = np.logical_or(kappa < curvature_bounds[0], kappa > curvature_bounds[1]).mean()

    return {
        "accel_out_of_bounds_rate": float(accel_oob),
        "curvature_out_of_bounds_rate": float(kappa_oob),
        "accel_mean": float(accel.mean()),
        "accel_std": float(accel.std()),
        "curvature_mean": float(kappa.mean()),
        "curvature_std": float(kappa.std()),
    }


def compute_comfort_metrics(
    pred_xyz: np.ndarray,
    pred_actions: np.ndarray | None = None,
    dt: float = 0.1,
) -> dict[str, float]:
    """Compute comfort/stability metrics.

    Args:
        pred_xyz: (B, [S,] T, 2or3) predicted positions
        pred_actions: (B, [S,] T, 2) optional actions (accel, curvature)
        dt: time step in seconds

    Returns:
        dict with comfort metrics
    """
    results = {}

    # From trajectories: approximate lateral acceleration and jerk
    pos = pred_xyz[..., :2]  # (B, [S,] T, 2)
    if pos.ndim == 3:
        pos = pos[:, np.newaxis, :, :]

    # Velocity
    vel = np.diff(pos, axis=-2) / dt  # (B, S, T-1, 2)

    # Acceleration
    acc = np.diff(vel, axis=-2) / dt  # (B, S, T-2, 2)

    # Jerk (derivative of acceleration)
    jerk = np.diff(acc, axis=-2) / dt  # (B, S, T-3, 2)

    # Longitudinal jerk (along x-axis in ego frame, approximate)
    jerk_lon = jerk[..., 0]
    jerk_lon_rms = float(np.sqrt((jerk_lon**2).mean()))
    results["jerk_longitudinal_rms"] = jerk_lon_rms

    # Lateral acceleration
    acc_lat = acc[..., 1]
    acc_lat_rms = float(np.sqrt((acc_lat**2).mean()))
    results["acc_lateral_rms"] = acc_lat_rms

    # Lateral acceleration exceedance (threshold: 3 m/s²)
    lat_threshold = 3.0
    results["acc_lateral_exceed_rate"] = float((np.abs(acc_lat) > lat_threshold).mean())

    # If actions provided, compute curvature rate
    if pred_actions is not None:
        actions = pred_actions
        if actions.ndim == 3:
            actions = actions[:, np.newaxis, :, :]
        kappa = actions[..., 1]
        kappa_rate = np.diff(kappa, axis=-1) / dt
        kappa_rate_rms = float(np.sqrt((kappa_rate**2).mean()))
        results["curvature_rate_rms"] = kappa_rate_rms

        # Curvature rate exceedance (threshold: 0.1 rad/m/s)
        kr_threshold = 0.1
        results["curvature_rate_exceed_rate"] = float((np.abs(kappa_rate) > kr_threshold).mean())

    return results


def compute_all_metrics(
    pred_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    pred_actions: np.ndarray | None = None,
    dt: float = 0.1,
    horizons_s: list[float] | None = None,
) -> dict[str, float]:
    """Compute all metrics in one call.

    Args:
        pred_xyz: (B, num_samples, T, 2or3)
        gt_xyz: (B, T, 2or3)
        pred_actions: (B, num_samples, T, 2) optional
        dt: time step
        horizons_s: evaluation horizons

    Returns:
        Combined dict of all metrics
    """
    results = {}
    results.update(compute_ade_fde(pred_xyz, gt_xyz, dt=dt, horizons_s=horizons_s))
    results.update(compute_comfort_metrics(pred_xyz, pred_actions, dt=dt))

    if pred_actions is not None:
        results.update(compute_safety_metrics(pred_actions))

    return results


def format_report(metrics: dict, model_name: str = "model") -> str:
    """Format metrics dict into a readable report string."""
    lines = [f"=== Evaluation Report: {model_name} ===", ""]

    sections = {
        "Accuracy (lower is better)": [
            "minADE_1s", "minFDE_1s", "minADE_3s", "minFDE_3s",
            "minADE_6s", "minFDE_6s", "minADE_full",
        ],
        "Safety (lower is better)": [
            "accel_out_of_bounds_rate", "curvature_out_of_bounds_rate",
            "accel_mean", "accel_std", "curvature_mean", "curvature_std",
        ],
        "Comfort (lower is better)": [
            "jerk_longitudinal_rms", "acc_lateral_rms", "acc_lateral_exceed_rate",
            "curvature_rate_rms", "curvature_rate_exceed_rate",
        ],
    }

    for section_name, keys in sections.items():
        lines.append(f"--- {section_name} ---")
        for key in keys:
            if key in metrics:
                val = metrics[key]
                if "rate" in key:
                    lines.append(f"  {key:40s} {val:.4f} ({val*100:.2f}%)")
                else:
                    lines.append(f"  {key:40s} {val:.4f}")
        lines.append("")

    return "\n".join(lines)


def compare_models(reports: dict[str, dict]) -> str:
    """Generate a comparison table for multiple models.

    Args:
        reports: {model_name: metrics_dict}

    Returns:
        Formatted comparison string.
    """
    if not reports:
        return "No reports to compare."

    all_keys = []
    for m in reports.values():
        for k in m:
            if k not in all_keys:
                all_keys.append(k)

    model_names = list(reports.keys())
    col_width = max(15, max(len(n) for n in model_names) + 2)

    header = f"{'Metric':40s}" + "".join(f"{n:>{col_width}s}" for n in model_names)
    lines = ["=== Model Comparison ===", "", header, "-" * len(header)]

    for key in all_keys:
        row = f"{key:40s}"
        for name in model_names:
            val = reports[name].get(key)
            if val is not None:
                if "rate" in key:
                    row += f"{val*100:>{col_width}.2f}%"
                else:
                    row += f"{val:>{col_width}.4f}"
            else:
                row += f"{'N/A':>{col_width}s}"
        lines.append(row)

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trajectory predictions")
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to predictions .pt file")
    parser.add_argument("--output", type=str, default="eval_report.json",
                        help="Output JSON path")
    parser.add_argument("--model_name", type=str, default="model")
    args = parser.parse_args()

    data = torch.load(args.predictions, map_location="cpu", weights_only=False)
    pred_xyz = data["pred_xyz"].numpy()
    gt_xyz = data["gt_xyz"].numpy()
    pred_actions = data.get("pred_actions")
    if pred_actions is not None:
        pred_actions = pred_actions.numpy()

    metrics = compute_all_metrics(pred_xyz, gt_xyz, pred_actions)
    report = format_report(metrics, args.model_name)
    print(report)

    with open(args.output, "w") as f:
        json.dump({"model": args.model_name, "metrics": metrics}, f, indent=2)
    print(f"\nSaved to {args.output}")

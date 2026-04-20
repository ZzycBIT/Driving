#!/usr/bin/env python3
"""
Step I1 — Build reward-model dataset from multi-trajectory predictions.

Input npz expected keys (from step_d_eval_subsets.py --save_npz):
  - preds: (N, K, T, 3)
  - gts: (N, T, 3)
  - tokens: (N,)
  - tags_list: (N,) object[list[str]] (optional)

Output npz contains flattened candidate features and group indexing for
training a trajectory reranker (Step I2).
"""

import argparse
import json
from pathlib import Path

import numpy as np


def _safe_rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x))))


def _traj_features_xy(xy: np.ndarray, dt: float) -> list[float]:
    dxy = np.diff(xy, axis=0)
    vel = dxy / max(dt, 1e-6)
    speed = np.linalg.norm(vel, axis=-1)

    acc = np.diff(vel, axis=0) / max(dt, 1e-6)
    jerk = np.diff(acc, axis=0) / max(dt, 1e-6)

    heading = np.arctan2(np.clip(vel[:, 1], -1e9, 1e9), np.clip(vel[:, 0], -1e9, 1e9))
    heading_unwrap = np.unwrap(heading) if heading.size > 0 else heading
    heading_rate = np.diff(heading_unwrap) / max(dt, 1e-6)

    speed_mid = speed[1:] if speed.shape[0] > 1 else np.array([], dtype=np.float32)
    curvature_proxy = heading_rate / (speed_mid + 1e-3) if heading_rate.size > 0 else np.array([])

    path_len = float(np.linalg.norm(dxy, axis=-1).sum()) if dxy.size > 0 else 0.0
    end_dist = float(np.linalg.norm(xy[-1] - xy[0])) if xy.shape[0] > 0 else 0.0

    mean_speed = float(speed.mean()) if speed.size > 0 else 0.0
    max_speed = float(speed.max()) if speed.size > 0 else 0.0

    acc_lon_rms = _safe_rms(acc[:, 0] if acc.size > 0 else np.array([]))
    acc_lat_rms = _safe_rms(acc[:, 1] if acc.size > 0 else np.array([]))
    jerk_lon_rms = _safe_rms(jerk[:, 0] if jerk.size > 0 else np.array([]))

    heading_change = float(np.abs(np.diff(heading_unwrap)).sum()) if heading_unwrap.size > 1 else 0.0
    curv_abs_mean = float(np.mean(np.abs(curvature_proxy))) if curvature_proxy.size > 0 else 0.0
    curv_abs_max = float(np.max(np.abs(curvature_proxy))) if curvature_proxy.size > 0 else 0.0

    return [
        path_len,
        end_dist,
        mean_speed,
        max_speed,
        acc_lon_rms,
        acc_lat_rms,
        jerk_lon_rms,
        heading_change,
        curv_abs_mean,
        curv_abs_max,
    ]


def _compute_error_targets(preds: np.ndarray, gts: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_xy = preds[..., :2]
    gt_xy = gts[..., :2]

    disp = np.linalg.norm(pred_xy - gt_xy[:, None, :, :], axis=-1)  # (N, K, T)

    t1 = max(1, min(int(round(1.0 / dt)), disp.shape[-1]))
    t3 = max(1, min(int(round(3.0 / dt)), disp.shape[-1]))

    ade_full = disp.mean(axis=-1)
    ade_1s = disp[:, :, :t1].mean(axis=-1)
    ade_3s = disp[:, :, :t3].mean(axis=-1)

    return ade_full.astype(np.float32), ade_1s.astype(np.float32), ade_3s.astype(np.float32)


def _normalize_tags(tags) -> list[str]:
    if tags is None:
        return ["all"]
    if isinstance(tags, np.ndarray):
        tags = tags.tolist()
    if isinstance(tags, str):
        tags = [tags]
    tags = [str(t) for t in tags] if tags else ["all"]
    if "all" not in tags:
        tags = ["all"] + tags
    return tags


def main():
    parser = argparse.ArgumentParser(description="Step I1 reward dataset builder")
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--output_npz", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--dt", type=float, default=0.1)
    args = parser.parse_args()

    d = np.load(args.input_npz, allow_pickle=True)
    preds = d["preds"]
    gts = d["gts"]
    tokens = d["tokens"]
    tags_list = d["tags_list"] if "tags_list" in d else np.array([None] * len(tokens), dtype=object)

    if preds.ndim != 4:
        raise ValueError(f"preds shape must be (N,K,T,3), got {preds.shape}")
    if gts.ndim != 3:
        raise ValueError(f"gts shape must be (N,T,3), got {gts.shape}")

    n, k, _, _ = preds.shape
    if len(tokens) != n:
        raise ValueError("tokens length mismatch with preds")

    tag_vocab = sorted({tag for tags in tags_list for tag in _normalize_tags(tags) if tag != "all"})

    feature_names = [
        "path_len",
        "end_dist",
        "mean_speed",
        "max_speed",
        "acc_lon_rms",
        "acc_lat_rms",
        "jerk_lon_rms",
        "heading_change_abs_sum",
        "curvature_abs_mean",
        "curvature_abs_max",
    ] + [f"tag_{t}" for t in tag_vocab]

    ade_full, ade_1s, ade_3s = _compute_error_targets(preds, gts, dt=args.dt)
    oracle_idx = ade_full.argmin(axis=1).astype(np.int64)

    rows_x = []
    rows_group = []
    rows_local_k = []
    rows_ade_full = []
    rows_ade_1s = []
    rows_ade_3s = []

    for i in range(n):
        tags = _normalize_tags(tags_list[i])
        tag_vec = [1.0 if t in tags else 0.0 for t in tag_vocab]

        for j in range(k):
            feat = _traj_features_xy(preds[i, j, :, :2], dt=args.dt)
            rows_x.append(feat + tag_vec)
            rows_group.append(i)
            rows_local_k.append(j)
            rows_ade_full.append(float(ade_full[i, j]))
            rows_ade_1s.append(float(ade_1s[i, j]))
            rows_ade_3s.append(float(ade_3s[i, j]))

    x = np.asarray(rows_x, dtype=np.float32)
    group_ids = np.asarray(rows_group, dtype=np.int64)
    local_k = np.asarray(rows_local_k, dtype=np.int64)
    y_ade_full = np.asarray(rows_ade_full, dtype=np.float32)
    y_ade_1s = np.asarray(rows_ade_1s, dtype=np.float32)
    y_ade_3s = np.asarray(rows_ade_3s, dtype=np.float32)

    out_npz = Path(args.output_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        x=x,
        group_ids=group_ids,
        local_k=local_k,
        y_ade_full=y_ade_full,
        y_ade_1s=y_ade_1s,
        y_ade_3s=y_ade_3s,
        oracle_idx=oracle_idx,
        tokens=np.asarray(tokens, dtype=object),
        feature_names=np.asarray(feature_names, dtype=object),
        tag_vocab=np.asarray(tag_vocab, dtype=object),
        num_samples=np.asarray([n], dtype=np.int64),
        num_candidates=np.asarray([k], dtype=np.int64),
    )

    report = {
        "input_npz": args.input_npz,
        "output_npz": str(out_npz),
        "num_samples": int(n),
        "num_candidates": int(k),
        "num_rows": int(x.shape[0]),
        "num_features": int(x.shape[1]),
        "tag_vocab": tag_vocab,
        "oracle_ade_full": {
            "mean": float(np.mean(ade_full[np.arange(n), oracle_idx])),
            "median": float(np.median(ade_full[np.arange(n), oracle_idx])),
            "p90": float(np.quantile(ade_full[np.arange(n), oracle_idx], 0.9)),
        },
        "candidate_ade_full": {
            "mean": float(y_ade_full.mean()),
            "median": float(np.median(y_ade_full)),
            "p90": float(np.quantile(y_ade_full, 0.9)),
        },
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

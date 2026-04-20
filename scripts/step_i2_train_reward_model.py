#!/usr/bin/env python3
"""
Step I2 — Train lightweight reward model for trajectory reranking.

Trains a simple linear reward model on the dataset from Step I1.
Model predicts negative quality score (lower predicted ADE is better).
"""

import argparse
import json
from pathlib import Path

import numpy as np


def _fit_linear_ridge(x: np.ndarray, y: np.ndarray, l2: float) -> tuple[np.ndarray, float]:
    n, d = x.shape
    x_aug = np.concatenate([x, np.ones((n, 1), dtype=x.dtype)], axis=1)
    eye = np.eye(d + 1, dtype=x.dtype)
    eye[-1, -1] = 0.0  # do not regularize bias
    a = x_aug.T @ x_aug + l2 * eye
    b = x_aug.T @ y
    w_aug = np.linalg.solve(a, b)
    return w_aug[:-1], float(w_aug[-1])


def _groupwise_top1_metrics(
    pred_score: np.ndarray,
    y_ade_full: np.ndarray,
    group_ids: np.ndarray,
    local_k: np.ndarray,
) -> dict:
    unique_groups = np.unique(group_ids)
    picked_ade = []
    oracle_ade = []
    first_ade = []
    top1_hit = 0
    valid_groups = 0

    for gid in unique_groups:
        mask = group_ids == gid
        if not np.any(mask):
            continue

        s = pred_score[mask]
        ade = y_ade_full[mask]
        ks = local_k[mask]
        if s.size == 0 or ade.size == 0 or ks.size == 0:
            continue

        idx_pred = int(np.argmin(s))
        idx_oracle = int(np.argmin(ade))

        picked_ade.append(float(ade[idx_pred]))
        oracle_ade.append(float(ade[idx_oracle]))

        first_idx = int(np.argmin(np.abs(ks - 0)))
        first_ade.append(float(ade[first_idx]))

        if idx_pred == idx_oracle:
            top1_hit += 1
        valid_groups += 1

    if valid_groups == 0:
        return {
            "n_groups": 0,
            "top1_oracle_hit_rate": 0.0,
            "picked_ade_full_mean": float("nan"),
            "oracle_ade_full_mean": float("nan"),
            "first_ade_full_mean": float("nan"),
            "picked_vs_first_gain": float("nan"),
            "oracle_gap": float("nan"),
        }

    picked_ade = np.asarray(picked_ade, dtype=np.float32)
    oracle_ade = np.asarray(oracle_ade, dtype=np.float32)
    first_ade = np.asarray(first_ade, dtype=np.float32)

    return {
        "n_groups": int(valid_groups),
        "top1_oracle_hit_rate": float(top1_hit / valid_groups),
        "picked_ade_full_mean": float(picked_ade.mean()),
        "oracle_ade_full_mean": float(oracle_ade.mean()),
        "first_ade_full_mean": float(first_ade.mean()),
        "picked_vs_first_gain": float(first_ade.mean() - picked_ade.mean()),
        "oracle_gap": float(picked_ade.mean() - oracle_ade.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="Step I2 reward model training")
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--output_model", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--target", type=str, default="ade_full", choices=["ade_full", "ade_1s", "ade_3s"])
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    d = np.load(args.input_npz, allow_pickle=True)
    x = np.asarray(d["x"], dtype=np.float32)
    group_ids = np.asarray(d["group_ids"], dtype=np.int64)
    local_k = np.asarray(d["local_k"], dtype=np.int64)
    feature_names = np.asarray(d["feature_names"], dtype=object)

    if args.target == "ade_full":
        y = np.asarray(d["y_ade_full"], dtype=np.float32)
    elif args.target == "ade_1s":
        y = np.asarray(d["y_ade_1s"], dtype=np.float32)
    else:
        y = np.asarray(d["y_ade_3s"], dtype=np.float32)

    n_groups = int(group_ids.max()) + 1
    rng = np.random.default_rng(args.seed)
    all_groups = np.arange(n_groups)
    rng.shuffle(all_groups)

    n_val = int(round(n_groups * args.val_ratio))
    n_val = min(max(n_val, 1), max(n_groups - 1, 1))

    val_groups = set(all_groups[:n_val].tolist())
    train_mask = np.array([gid not in val_groups for gid in group_ids], dtype=bool)
    val_mask = ~train_mask

    x_train = x[train_mask]
    y_train = y[train_mask]
    x_val = x[val_mask]
    y_val = y[val_mask]

    mu = x_train.mean(axis=0, keepdims=True)
    sigma = x_train.std(axis=0, keepdims=True)
    sigma = np.where(sigma < 1e-6, 1.0, sigma)

    x_train_n = (x_train - mu) / sigma
    x_val_n = (x_val - mu) / sigma

    w, b = _fit_linear_ridge(x_train_n, y_train, l2=args.l2)

    pred_train = x_train_n @ w + b
    pred_val = x_val_n @ w + b

    train_mse = float(np.mean((pred_train - y_train) ** 2))
    val_mse = float(np.mean((pred_val - y_val) ** 2))

    pred_all = ((x - mu) / sigma) @ w + b

    train_group_metrics = _groupwise_top1_metrics(
        pred_all[train_mask], y[train_mask], group_ids[train_mask], local_k[train_mask]
    )
    val_group_metrics = _groupwise_top1_metrics(
        pred_all[val_mask], y[val_mask], group_ids[val_mask], local_k[val_mask]
    )
    all_group_metrics = _groupwise_top1_metrics(pred_all, y, group_ids, local_k)

    out_model = Path(args.output_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_model,
        w=w.astype(np.float32),
        b=np.asarray([b], dtype=np.float32),
        mu=mu.astype(np.float32),
        sigma=sigma.astype(np.float32),
        feature_names=feature_names,
        target=np.asarray([args.target], dtype=object),
    )

    report = {
        "input_npz": args.input_npz,
        "output_model": str(out_model),
        "target": args.target,
        "l2": args.l2,
        "train_rows": int(train_mask.sum()),
        "val_rows": int(val_mask.sum()),
        "train_groups": int(len(set(group_ids[train_mask].tolist()))),
        "val_groups": int(len(set(group_ids[val_mask].tolist()))),
        "train_mse": train_mse,
        "val_mse": val_mse,
        "group_metrics": {
            "train": train_group_metrics,
            "val": val_group_metrics,
            "all": all_group_metrics,
        },
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

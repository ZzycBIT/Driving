#!/usr/bin/env python3
"""
Step I3 — Rerank trajectories using reward model and evaluate.

Supports both linear reward models from Step I2 and MLP checkpoints from
Step I2 (MLP). Reports three-way comparison:
  1) k=0 baseline candidate
  2) reward-reranked top1 candidate
  3) oracle best-of-K upper bound
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from step_c_eval_metrics import compute_all_metrics
from step_i1_build_reward_dataset import _normalize_tags, _traj_features_xy


def _extract_features(preds: np.ndarray, tags_list, tag_vocab: list[str], dt: float) -> np.ndarray:
    n, k, _, _ = preds.shape
    rows = []
    for i in range(n):
        tags = _normalize_tags(tags_list[i]) if tags_list is not None else ["all"]
        tag_vec = [1.0 if t in tags else 0.0 for t in tag_vocab]
        for j in range(k):
            base_feat = _traj_features_xy(preds[i, j, :, :2], dt=dt)
            rows.append(base_feat + tag_vec)
    return np.asarray(rows, dtype=np.float32)


def _load_model_feature_names(model_path: str) -> list[str]:
    suffix = Path(model_path).suffix.lower()
    if suffix == ".pt":
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        if "feature_names" not in ckpt:
            raise ValueError(f"Reward model missing feature_names: {model_path}")
        return [str(v) for v in ckpt["feature_names"].tolist()]

    rm = np.load(model_path, allow_pickle=True)
    return [str(v) for v in rm["feature_names"].tolist()]


def _predict_scores_with_model(model_path: str, x: np.ndarray) -> np.ndarray:
    suffix = Path(model_path).suffix.lower()
    if suffix == ".pt":
        from step_i2_train_reward_mlp import RewardMLP

        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        if ckpt.get("model_type") != "mlp":
            raise ValueError(f"Unsupported .pt reward model format: {model_path}")

        mu = np.asarray(ckpt["mu"], dtype=np.float32)
        sigma = np.asarray(ckpt["sigma"], dtype=np.float32)
        x_n = (x - mu) / np.where(np.abs(sigma) < 1e-6, 1.0, sigma)

        model = RewardMLP(
            in_dim=int(ckpt["input_dim"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            depth=int(ckpt["depth"]),
            dropout=float(ckpt["dropout"]),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.no_grad():
            scores = model(torch.from_numpy(x_n)).cpu().numpy()
        feature_names = [str(v) for v in ckpt["feature_names"].tolist()]
        return scores.astype(np.float32), feature_names

    rm = np.load(model_path, allow_pickle=True)
    w = np.asarray(rm["w"], dtype=np.float32)
    b = float(np.asarray(rm["b"]).reshape(-1)[0])
    mu = np.asarray(rm["mu"], dtype=np.float32)
    sigma = np.asarray(rm["sigma"], dtype=np.float32)
    x_n = (x - mu) / np.where(np.abs(sigma) < 1e-6, 1.0, sigma)
    scores = x_n @ w + b
    feature_names = [str(v) for v in rm["feature_names"].tolist()]
    return scores.astype(np.float32), feature_names


def _compute_subset_metrics(preds_top1: np.ndarray, gts: np.ndarray, tags_list) -> dict:
    subset_preds = defaultdict(list)
    subset_gts = defaultdict(list)

    for i in range(len(preds_top1)):
        tags = _normalize_tags(tags_list[i]) if tags_list is not None else ["all"]
        for tag in tags:
            subset_preds[tag].append(preds_top1[i])
            subset_gts[tag].append(gts[i])

    results = {}
    for name in sorted(subset_preds.keys()):
        p = np.stack(subset_preds[name], axis=0)
        g = np.stack(subset_gts[name], axis=0)
        m = compute_all_metrics(p, g)
        m["count"] = int(len(p))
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
    parser = argparse.ArgumentParser(description="Step I3 rerank and eval")
    parser.add_argument("--input_npz", type=str, required=True,
                        help="Raw preds npz from step_d_eval_subsets.py --save_npz")
    parser.add_argument("--reward_model", type=str, required=True,
                        help="Model npz from step_i2_train_reward_model.py")
    parser.add_argument("--output_npz", type=str, required=True,
                        help="Output top1 preds npz")
    parser.add_argument("--output_json", type=str, required=True,
                        help="Evaluation report json")
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--tag", type=str, default="step_i3_rerank")
    args = parser.parse_args()

    d = np.load(args.input_npz, allow_pickle=True)
    preds = d["preds"]  # (N,K,T,3)
    gts = d["gts"]
    tokens = d["tokens"]
    tags_list = d["tags_list"] if "tags_list" in d else np.array([None] * len(tokens), dtype=object)

    feature_names = _load_model_feature_names(args.reward_model)
    tag_vocab = [name[len("tag_"):] for name in feature_names if name.startswith("tag_")]
    x = _extract_features(preds, tags_list, tag_vocab, dt=args.dt)
    score, _ = _predict_scores_with_model(args.reward_model, x)

    n, k, _, _ = preds.shape
    score_2d = score.reshape(n, k)

    picked_idx = score_2d.argmin(axis=1)
    oracle_idx = np.linalg.norm(preds[..., :2] - gts[:, None, :, :2], axis=-1).mean(axis=-1).argmin(axis=1)

    top1_preds = preds[np.arange(n), picked_idx][:, None, :, :]
    baseline_preds = preds[:, :1, :, :]
    oracle_preds = preds[np.arange(n), oracle_idx][:, None, :, :]

    results_before = _compute_subset_metrics(baseline_preds, gts, tags_list)
    results_after = _compute_subset_metrics(top1_preds, gts, tags_list)
    results_oracle = _compute_subset_metrics(oracle_preds, gts, tags_list)

    _print_summary(results_before, f"{args.tag} (before_k0)")
    _print_summary(results_after, f"{args.tag} (after_rerank)")
    _print_summary(results_oracle, f"{args.tag} (oracle_best_of_k)")

    out_npz = Path(args.output_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        preds=top1_preds,
        gts=gts,
        tokens=tokens,
        tags_list=tags_list,
        picked_idx=picked_idx.astype(np.int64),
        oracle_idx=oracle_idx.astype(np.int64),
    )

    hit_rate = float(np.mean(picked_idx == oracle_idx))
    report = {
        "tag": args.tag,
        "input_npz": args.input_npz,
        "reward_model": args.reward_model,
        "picked_oracle_hit_rate": hit_rate,
        "picked_idx_mean": float(np.mean(picked_idx)),
        "before_k0": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results_before.items()},
        "after_rerank": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results_after.items()},
        "oracle_best_of_k": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results_oracle.items()},
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))

    print(f"\nSaved top1 npz: {out_npz}")
    print(f"Saved report json: {out_json}")
    print(f"Picked-vs-oracle hit rate: {hit_rate:.4f}")


if __name__ == "__main__":
    main()

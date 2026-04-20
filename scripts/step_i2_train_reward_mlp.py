#!/usr/bin/env python3
"""
Step I2 (MLP) — Train nonlinear reward model for trajectory reranking.

Builds on top of Step I1 features and trains a small MLP to predict candidate
trajectory quality. Supports either regression on ADE targets or pairwise ranking
within each sample group.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from step_i2_train_reward_model import _groupwise_top1_metrics


class RewardMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128, depth: int = 2, dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(max(depth, 1)):
            layers.extend([
                nn.Linear(d, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            d = hidden_dim
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _pick_target(data, target: str) -> np.ndarray:
    if target == "ade_full":
        return np.asarray(data["y_ade_full"], dtype=np.float32)
    if target == "ade_1s":
        return np.asarray(data["y_ade_1s"], dtype=np.float32)
    return np.asarray(data["y_ade_3s"], dtype=np.float32)


def _build_split_masks(group_ids: np.ndarray, val_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    unique_groups = np.unique(group_ids)
    rng = np.random.default_rng(seed)
    shuffled = unique_groups.copy()
    rng.shuffle(shuffled)

    n_val = int(round(len(unique_groups) * val_ratio))
    n_val = min(max(n_val, 1), max(len(unique_groups) - 1, 1))
    val_groups = set(shuffled[:n_val].tolist())

    val_mask = np.isin(group_ids, list(val_groups))
    train_mask = ~val_mask
    return train_mask, val_mask


def _pairwise_ranking_loss(
    pred_score: torch.Tensor,
    target: torch.Tensor,
    group_ids: torch.Tensor,
    max_pairs_per_group: int,
) -> torch.Tensor:
    losses = []
    unique_groups = torch.unique(group_ids)

    for gid in unique_groups:
        idx = torch.where(group_ids == gid)[0]
        if idx.numel() < 2:
            continue

        y = target[idx]
        s = pred_score[idx]

        order = torch.argsort(y)
        idx_sorted = idx[order]
        num_pairs = 0
        for a in range(len(idx_sorted)):
            for b in range(a + 1, len(idx_sorted)):
                ia = idx_sorted[a]
                ib = idx_sorted[b]
                if target[ia] == target[ib]:
                    continue
                losses.append(F.softplus(pred_score[ia] - pred_score[ib]))
                num_pairs += 1
                if num_pairs >= max_pairs_per_group:
                    break
            if num_pairs >= max_pairs_per_group:
                break

    if not losses:
        return pred_score.new_tensor(0.0)
    return torch.stack(losses).mean()


def _evaluate_group_metrics(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    group_ids: np.ndarray,
    local_k: np.ndarray,
    device: torch.device,
) -> tuple[float, dict]:
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(x).to(device)).cpu().numpy()
    mse = float(np.mean((pred - y) ** 2))
    metrics = _groupwise_top1_metrics(pred, y, group_ids, local_k)
    return mse, metrics


def main():
    parser = argparse.ArgumentParser(description="Step I2 MLP reward model training")
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--output_model", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--target", type=str, default="ade_full", choices=["ade_full", "ade_1s", "ade_3s"])
    parser.add_argument("--loss", type=str, default="pairwise", choices=["pairwise", "mse", "hybrid"])
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--pairwise_weight", type=float, default=1.0)
    parser.add_argument("--mse_weight", type=float, default=0.3)
    parser.add_argument("--max_pairs_per_group", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    d = np.load(args.input_npz, allow_pickle=True)
    x = np.asarray(d["x"], dtype=np.float32)
    y = _pick_target(d, args.target)
    group_ids = np.asarray(d["group_ids"], dtype=np.int64)
    local_k = np.asarray(d["local_k"], dtype=np.int64)
    feature_names = np.asarray(d["feature_names"], dtype=object)

    train_mask, val_mask = _build_split_masks(group_ids, args.val_ratio, args.seed)

    x_train = x[train_mask]
    y_train = y[train_mask]
    x_val = x[val_mask]
    y_val = y[val_mask]

    mu = x_train.mean(axis=0, keepdims=True)
    sigma = x_train.std(axis=0, keepdims=True)
    sigma = np.where(sigma < 1e-6, 1.0, sigma)

    x_train_n = ((x_train - mu) / sigma).astype(np.float32)
    x_val_n = ((x_val - mu) / sigma).astype(np.float32)
    x_all_n = ((x - mu) / sigma).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RewardMLP(
        in_dim=x.shape[1],
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_ds = TensorDataset(
        torch.from_numpy(x_train_n),
        torch.from_numpy(y_train),
        torch.from_numpy(group_ids[train_mask]),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    best_val_score = float("inf")
    best_state = None
    history = []

    for epoch in range(args.epochs):
        model.train()
        batch_losses = []

        for xb, yb, gb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            gb = gb.to(device)

            pred = model(xb)
            loss = pred.new_tensor(0.0)

            if args.loss in {"mse", "hybrid"}:
                loss = loss + args.mse_weight * F.smooth_l1_loss(pred, yb)
            if args.loss in {"pairwise", "hybrid"}:
                loss = loss + args.pairwise_weight * _pairwise_ranking_loss(
                    pred, yb, gb, max_pairs_per_group=args.max_pairs_per_group
                )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        train_mse, train_group = _evaluate_group_metrics(
            model, x_train_n, y_train, group_ids[train_mask], local_k[train_mask], device
        )
        val_mse, val_group = _evaluate_group_metrics(
            model, x_val_n, y_val, group_ids[val_mask], local_k[val_mask], device
        )
        val_score = val_group["picked_ade_full_mean"]

        history.append({
            "epoch": epoch + 1,
            "train_loss": float(np.mean(batch_losses)) if batch_losses else float("nan"),
            "train_mse": train_mse,
            "val_mse": val_mse,
            "val_picked_ade_full_mean": val_score,
            "val_top1_oracle_hit_rate": val_group["top1_oracle_hit_rate"],
        })

        if val_score < best_val_score:
            best_val_score = val_score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    train_mse, train_group = _evaluate_group_metrics(
        model, x_train_n, y_train, group_ids[train_mask], local_k[train_mask], device
    )
    val_mse, val_group = _evaluate_group_metrics(
        model, x_val_n, y_val, group_ids[val_mask], local_k[val_mask], device
    )
    all_mse, all_group = _evaluate_group_metrics(
        model, x_all_n, y, group_ids, local_k, device
    )

    out_model = Path(args.output_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "mlp",
            "state_dict": model.state_dict(),
            "input_dim": x.shape[1],
            "hidden_dim": args.hidden_dim,
            "depth": args.depth,
            "dropout": args.dropout,
            "mu": mu.astype(np.float32),
            "sigma": sigma.astype(np.float32),
            "feature_names": feature_names,
            "target": args.target,
        },
        out_model,
    )

    report = {
        "input_npz": args.input_npz,
        "output_model": str(out_model),
        "model_type": "mlp",
        "target": args.target,
        "loss": args.loss,
        "epochs": args.epochs,
        "train_rows": int(train_mask.sum()),
        "val_rows": int(val_mask.sum()),
        "train_groups": int(len(set(group_ids[train_mask].tolist()))),
        "val_groups": int(len(set(group_ids[val_mask].tolist()))),
        "train_mse": train_mse,
        "val_mse": val_mse,
        "all_mse": all_mse,
        "group_metrics": {
            "train": train_group,
            "val": val_group,
            "all": all_group,
        },
        "history": history,
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step H.6 — Build Phase B hard-mining weights from oracle ADE.

Consumes the oracle target npz from step_h5_build_oracle_targets.py and produces
an easy-to-inspect token->weight json for weighted sampling in step_c6_train_teacher.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def build_phaseb_weights(
    oracle_npz: str,
    base_weight: float = 1.0,
    min_weight: float = 1.0,
    max_weight: float = 6.0,
    exponent: float = 1.0,
) -> tuple[dict[str, float], dict]:
    data = np.load(oracle_npz, allow_pickle=True)
    if "tokens" not in data or "oracle_ade_full" not in data:
        raise ValueError(
            f"{oracle_npz} must contain 'tokens' and 'oracle_ade_full'"
        )

    tokens = data["tokens"]
    ade = np.asarray(data["oracle_ade_full"], dtype=np.float32)
    if len(tokens) != len(ade):
        raise ValueError("Length mismatch between tokens and oracle_ade_full")

    q50 = float(np.quantile(ade, 0.5))
    q90 = float(np.quantile(ade, 0.9))
    denom = max(q90 - q50, 1e-6)

    token_to_weight: dict[str, float] = {}
    for token, err in zip(tokens, ade, strict=False):
        hard_score = max(float(err) - q50, 0.0) / denom
        weight = base_weight + hard_score ** exponent
        weight = min(max(weight, min_weight), max_weight)
        token_to_weight[str(token)] = float(weight)

    weights = np.asarray(list(token_to_weight.values()), dtype=np.float32)
    report = {
        "oracle_npz": oracle_npz,
        "num_samples": int(len(tokens)),
        "oracle_ade_full": {
            "mean": float(ade.mean()),
            "median": float(np.median(ade)),
            "p90": float(np.quantile(ade, 0.9)),
        },
        "weight_params": {
            "base_weight": base_weight,
            "min_weight": min_weight,
            "max_weight": max_weight,
            "exponent": exponent,
        },
        "weight_summary": {
            "mean": float(weights.mean()),
            "median": float(np.median(weights)),
            "p90": float(np.quantile(weights, 0.9)),
            "max": float(weights.max()),
        },
        "token_to_weight": token_to_weight,
    }
    return token_to_weight, report


def main():
    parser = argparse.ArgumentParser(description="Build Phase B hard-mining weights")
    parser.add_argument("--oracle_npz", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--base_weight", type=float, default=1.0)
    parser.add_argument("--min_weight", type=float, default=1.0)
    parser.add_argument("--max_weight", type=float, default=6.0)
    parser.add_argument("--exponent", type=float, default=1.0)
    args = parser.parse_args()

    _, report = build_phaseb_weights(
        oracle_npz=args.oracle_npz,
        base_weight=args.base_weight,
        min_weight=args.min_weight,
        max_weight=args.max_weight,
        exponent=args.exponent,
    )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "saved_to": str(out_path),
        "num_samples": report["num_samples"],
        "weight_summary": report["weight_summary"],
    }, indent=2))


if __name__ == "__main__":
    main()

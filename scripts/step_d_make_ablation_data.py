#!/usr/bin/env python3
"""
Step D.8 — Generate ablation JSONL files.
==========================================
Creates modified semantic JSONL where specific slot groups are zeroed out
or randomly noised, for ablation experiments.

Usage:
    python step_d_make_ablation_data.py \
        --input_dir scripts/data/structured \
        --output_dir scripts/data/structured

Produces:
    ablation_no_rule.jsonl / ablation_no_rule_val.jsonl
    ablation_no_interact.jsonl / ablation_no_interact_val.jsonl
    ablation_noise_10.jsonl / ablation_noise_10_val.jsonl
    ablation_noise_30.jsonl / ablation_noise_30_val.jsonl
    ablation_noise_50.jsonl / ablation_noise_50_val.jsonl
"""

import argparse
import copy
import json
import random
from pathlib import Path

RULE_DEFAULTS = {
    "traffic_light": "unknown",
    "stop_required": 0,
    "speed_intent": "unknown",
    "yield_required": 0,
}

INTERACTION_DEFAULTS = {
    "focus_object_type": "none",
    "focus_relation": "unknown",
    "has_vru_risk": 0,
}

SLOT_VALUE_POOLS = {
    "rule": {
        "traffic_light": ["red", "yellow", "green", "unknown"],
        "stop_required": [0, 1],
        "speed_intent": ["keep", "slow_down", "accelerate", "unknown"],
        "yield_required": [0, 1],
    },
    "interaction": {
        "focus_object_type": ["car", "ped", "cyc", "none"],
        "focus_relation": ["front", "crossing", "left", "right", "unknown"],
        "has_vru_risk": [0, 1],
    },
}


def zero_rule_slots(rec: dict) -> dict:
    rec = copy.deepcopy(rec)
    slots = rec.get("semantic_slots", {})
    slots["rule"] = copy.deepcopy(RULE_DEFAULTS)
    rec["semantic_slots"] = slots
    return rec


def zero_interaction_slots(rec: dict) -> dict:
    rec = copy.deepcopy(rec)
    slots = rec.get("semantic_slots", {})
    slots["interaction"] = copy.deepcopy(INTERACTION_DEFAULTS)
    rec["semantic_slots"] = slots
    return rec


def noise_slots(rec: dict, noise_rate: float) -> dict:
    """Randomly replace each slot value with a random alternative."""
    rec = copy.deepcopy(rec)
    slots = rec.get("semantic_slots", {})

    for group_name, pool in SLOT_VALUE_POOLS.items():
        group = slots.get(group_name, {})
        for slot_name, values in pool.items():
            if slot_name in group and random.random() < noise_rate:
                current = group[slot_name]
                alternatives = [v for v in values if v != current]
                if alternatives:
                    group[slot_name] = random.choice(alternatives)
        slots[group_name] = group

    rec["semantic_slots"] = slots
    return rec


def process_file(input_path: str, output_path: str, transform_fn, **kwargs):
    records = []
    with open(input_path) as f:
        for line in f:
            rec = json.loads(line)
            records.append(transform_fn(rec, **kwargs))

    with open(output_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"  {output_path}: {len(records)} records")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="scripts/data/structured")
    parser.add_argument("--output_dir", type=str, default="scripts/data/structured")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)

    train_path = str(in_dir / "train.jsonl")
    val_path = str(in_dir / "val.jsonl")

    print("Generating ablation data...")

    print("\n1. No rule slots:")
    process_file(train_path, str(out_dir / "ablation_no_rule.jsonl"), zero_rule_slots)
    process_file(val_path, str(out_dir / "ablation_no_rule_val.jsonl"), zero_rule_slots)

    print("\n2. No interaction slots:")
    process_file(train_path, str(out_dir / "ablation_no_interact.jsonl"), zero_interaction_slots)
    process_file(val_path, str(out_dir / "ablation_no_interact_val.jsonl"), zero_interaction_slots)

    for rate in [0.1, 0.3, 0.5]:
        pct = int(rate * 100)
        print(f"\n3. Noise {pct}%:")
        random.seed(args.seed)
        process_file(train_path, str(out_dir / f"ablation_noise_{pct}.jsonl"),
                     noise_slots, noise_rate=rate)
        random.seed(args.seed + 1)
        process_file(val_path, str(out_dir / f"ablation_noise_{pct}_val.jsonl"),
                     noise_slots, noise_rate=rate)

    print("\nDone!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step B.2 — Extract Structured Semantic Slots from nuScenes-QA
==============================================================
Can run on ANY machine (does NOT need nuScenes images/lidar).

Requirements:
    pip install tqdm   (optional, for progress bar)

Inputs:
    1. nuscenes_sample_index.json   (from step_b1)
    2. NuScenes_train_questions.json
    3. NuScenes_val_questions.json

Outputs:
    output_dir/
    ├── train.jsonl     (one JSON line per sample)
    ├── val.jsonl
    ├── test.jsonl      (held-out from val scenes)
    └── slot_stats.json (coverage / distribution stats)

Usage:
    python step_b2_extract_slots.py \
        --index      nuscenes_sample_index.json \
        --qa_train   NuScenes_train_questions.json \
        --qa_val     NuScenes_val_questions.json \
        --output_dir data/structured \
        --test_ratio 0.5
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x


# ═══════════════════════════════════════════════════════════════════════
#  Slot Extraction Rules
# ═══════════════════════════════════════════════════════════════════════

# ---- helpers ----

_RELATION_PATTERNS = [
    (re.compile(r"to the front left of me", re.I), "front"),
    (re.compile(r"to the front right of me", re.I), "front"),
    (re.compile(r"to the front of me", re.I), "front"),
    (re.compile(r"to the back left of me", re.I), "back"),
    (re.compile(r"to the back right of me", re.I), "back"),
    (re.compile(r"to the back of me", re.I), "back"),
    (re.compile(r"to the left of me", re.I), "left"),
    (re.compile(r"to the right of me", re.I), "right"),
]

_OBJECT_MAP = {
    "pedestrian": "ped",
    "bicycle": "cyc",
    "motorcycle": "cyc",
    "with rider": "cyc",
    "without rider": "cyc",
    "car": "car",
    "truck": "car",
    "bus": "car",
    "construction vehicle": "car",
    "trailer": "car",
}

_VRU_TYPES = {"pedestrian", "bicycle", "motorcycle"}


def _extract_relation_to_ego(question: str) -> str | None:
    """Extract spatial relation of an object to ego from question text."""
    for pattern, relation in _RELATION_PATTERNS:
        if pattern.search(question):
            return relation
    return None


def _is_ego_centric(question: str) -> bool:
    """Check if the question is about objects relative to ego ('me')."""
    return " of me" in question.lower() or "visible" in question.lower()


def extract_slots(qa_list: list[dict]) -> dict:
    """
    Extract structured semantic slots from a list of QA pairs for one sample_token.

    Strategy:
        1. Scan all QAs, build evidence lists for each slot
        2. Resolve conflicts with priority rules
        3. Return final slot dict

    Returns:
        dict with keys matching the semantic schema
    """
    # ── Evidence accumulators ──
    vru_moving_near_ego = False         # has_vru_risk
    vru_types_near_ego = []             # for focus_object_type
    objects_front = []                  # (object_type, status) for things in front
    objects_near_ego = []               # (object_type, relation, status)
    ego_centric_exist_yes = []          # exist questions answered "yes"
    ego_centric_exist_no = []           # exist questions answered "no"
    moving_counts = Counter()           # moving object counts
    stopped_in_front = False            # stopped/parked object in front

    for qa in qa_list:
        q = qa["question"].lower()
        a = qa["answer"].lower()
        ttype = qa.get("template_type", "")

        relation = _extract_relation_to_ego(q)
        is_ego = _is_ego_centric(q)

        # ── Exist template: "Are any moving Xs visible?" ──
        if ttype == "exist" and is_ego:
            if a == "yes":
                ego_centric_exist_yes.append(q)

                # Check for moving VRU
                for vru in _VRU_TYPES:
                    if vru in q and "moving" in q:
                        vru_moving_near_ego = True
                        vru_types_near_ego.append(vru)

                # Check for moving objects with relation
                if relation:
                    for obj_key in _OBJECT_MAP:
                        if obj_key in q:
                            status = "moving" if "moving" in q else "unknown"
                            objects_near_ego.append((_OBJECT_MAP[obj_key], relation, status))
                            if relation == "front":
                                objects_front.append((_OBJECT_MAP[obj_key], status))

            elif a == "no":
                ego_centric_exist_no.append(q)

        # ── Object template: "What is the thing to the front of me?" ──
        elif ttype == "object" and relation:
            mapped = _OBJECT_MAP.get(a, None)
            if mapped:
                objects_near_ego.append((mapped, relation, "unknown"))
                if relation == "front":
                    objects_front.append((mapped, "unknown"))
                if a in _VRU_TYPES:
                    vru_types_near_ego.append(a)

        # ── Status template: "What is the status of the car to the front of me?" ──
        elif ttype == "status" and relation:
            # Try to extract object type from question
            obj_type = None
            for key in _OBJECT_MAP:
                if key in q:
                    obj_type = _OBJECT_MAP[key]
                    break

            if obj_type:
                objects_near_ego.append((obj_type, relation, a))
                if relation == "front":
                    objects_front.append((obj_type, a))
                    if a in ("stopped", "parked"):
                        stopped_in_front = True
                if a == "moving" and key in _VRU_TYPES:
                    vru_moving_near_ego = True
                    vru_types_near_ego.append(key)

        # ── Count template: "How many moving cars are there?" ──
        elif ttype == "count":
            try:
                count_val = int(a)
            except ValueError:
                count_val = 0
            if "moving" in q:
                for obj_key in _OBJECT_MAP:
                    if obj_key in q:
                        moving_counts[_OBJECT_MAP[obj_key]] += count_val
                        break

    # ═══════════════════════════════════════════════════════════════════
    #  Slot Resolution
    # ═══════════════════════════════════════════════════════════════════

    # ── has_vru_risk ──
    has_vru_risk = 1 if vru_moving_near_ego else 0

    # ── focus_object_type (priority: ped > cyc > car) ──
    focus_object_type = "none"
    if objects_front:
        # Prioritize VRU in front
        front_types = [t for t, _ in objects_front]
        if "ped" in front_types:
            focus_object_type = "ped"
        elif "cyc" in front_types:
            focus_object_type = "cyc"
        elif "car" in front_types:
            focus_object_type = "car"
    elif objects_near_ego:
        # Fall back to any near-ego object
        near_types = [t for t, _, _ in objects_near_ego]
        if "ped" in near_types:
            focus_object_type = "ped"
        elif "cyc" in near_types:
            focus_object_type = "cyc"
        elif "car" in near_types:
            focus_object_type = "car"

    # ── focus_relation (relation of the most critical object) ──
    focus_relation = "unknown"
    if focus_object_type != "none":
        # Find the relation for the focus object type, prefer front
        for obj_type, rel, _ in objects_near_ego:
            if obj_type == focus_object_type:
                focus_relation = rel
                if rel == "front":
                    break  # front is highest priority, stop searching

    # ── stop_required ──
    stop_required = 1 if stopped_in_front else 0

    # ── speed_intent ──
    if stopped_in_front:
        speed_intent = "slow_down"
    elif has_vru_risk and focus_relation == "front":
        speed_intent = "slow_down"
    elif moving_counts and not objects_front:
        speed_intent = "keep"
    else:
        speed_intent = "unknown"

    # ── yield_required ──
    yield_required = 0
    if has_vru_risk and focus_relation in ("front", "crossing"):
        yield_required = 1
    elif focus_object_type == "ped" and focus_relation == "front":
        yield_required = 1

    # ── traffic_light (CANNOT extract from QA) ──
    traffic_light = "unknown"

    # ── lane_intent (CANNOT extract from QA) ──
    lane_intent = "unknown"

    return {
        "rule": {
            "traffic_light": traffic_light,
            "stop_required": stop_required,
            "speed_intent": speed_intent,
            "yield_required": yield_required,
        },
        "interaction": {
            "focus_object_type": focus_object_type,
            "focus_relation": focus_relation,
            "has_vru_risk": has_vru_risk,
        },
        "lane": {
            "lane_intent": lane_intent,
        },
        "_evidence": {
            "num_qa": len(qa_list),
            "num_ego_centric_yes": len(ego_centric_exist_yes),
            "num_objects_front": len(objects_front),
            "num_objects_near": len(objects_near_ego),
            "vru_types": list(set(vru_types_near_ego)),
            "moving_counts": dict(moving_counts),
        },
    }


# ═══════════════════════════════════════════════════════════════════════
#  Main Pipeline
# ═══════════════════════════════════════════════════════════════════════

def group_qa_by_token(questions: list[dict]) -> dict[str, list[dict]]:
    """Group QA list by sample_token."""
    grouped = defaultdict(list)
    for q in questions:
        grouped[q["sample_token"]].append(q)
    return dict(grouped)


def split_val_scenes(scenes: dict, index_samples: dict, test_ratio: float = 0.5, seed: int = 42):
    """
    Split val scenes into val and test by scene (not by sample).
    Returns: (val_scene_tokens, test_scene_tokens)
    """
    import random
    rng = random.Random(seed)

    val_scene_tokens = [
        st for st, s in scenes.items() if s.get("qa_split") == "val"
    ]
    rng.shuffle(val_scene_tokens)

    n_test = int(len(val_scene_tokens) * test_ratio)
    test_scenes = set(val_scene_tokens[:n_test])
    val_scenes = set(val_scene_tokens[n_test:])

    return val_scenes, test_scenes


def main():
    parser = argparse.ArgumentParser(description="Extract semantic slots from nuScenes-QA")
    parser.add_argument("--index", type=str, required=True, help="nuscenes_sample_index.json from step_b1")
    parser.add_argument("--qa_train", type=str, required=True, help="NuScenes_train_questions.json")
    parser.add_argument("--qa_val", type=str, required=True, help="NuScenes_val_questions.json")
    parser.add_argument("--output_dir", type=str, default="data/structured", help="Output directory")
    parser.add_argument("--test_ratio", type=float, default=0.5, help="Fraction of val scenes to hold out as test")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for val/test split")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── 1. Load index ──────────────────────────────────────────────────
    print(f"Loading index: {args.index}")
    with open(args.index) as f:
        index_data = json.load(f)

    samples_index = index_data["samples"]
    scenes = index_data["scenes"]
    print(f"  → {len(samples_index)} matched samples, {len(scenes)} scenes")

    matched_tokens = set(samples_index.keys())

    # ── 2. Load QA ─────────────────────────────────────────────────────
    print(f"Loading QA files...")
    with open(args.qa_train) as f:
        qa_train = json.load(f)["questions"]
    with open(args.qa_val) as f:
        qa_val = json.load(f)["questions"]

    all_qa = qa_train + qa_val
    qa_grouped = group_qa_by_token(all_qa)
    print(f"  → {len(all_qa)} total QA, {len(qa_grouped)} unique tokens")

    # Filter to matched tokens only
    qa_grouped = {t: qs for t, qs in qa_grouped.items() if t in matched_tokens}
    print(f"  → {len(qa_grouped)} tokens after filtering to matched")

    # ── 3. Split val → val + test ──────────────────────────────────────
    val_scene_set, test_scene_set = split_val_scenes(scenes, samples_index, args.test_ratio, args.seed)
    train_scene_set = {st for st, s in scenes.items() if s.get("qa_split") == "train"}

    print(f"\n=== Split ===")
    print(f"  Train scenes: {len(train_scene_set)}")
    print(f"  Val scenes:   {len(val_scene_set)}")
    print(f"  Test scenes:  {len(test_scene_set)}")

    def get_split(sample_token: str) -> str:
        scene_token = samples_index[sample_token]["scene_token"]
        if scene_token in train_scene_set:
            return "train"
        elif scene_token in val_scene_set:
            return "val"
        elif scene_token in test_scene_set:
            return "test"
        else:
            return "unknown"

    # ── 4. Extract slots ───────────────────────────────────────────────
    print(f"\nExtracting semantic slots...")
    results = {"train": [], "val": [], "test": []}
    slot_stats = defaultdict(lambda: defaultdict(int))  # slot_name → value → count

    for token in tqdm(sorted(qa_grouped.keys()), desc="Extracting"):
        qa_list = qa_grouped[token]
        split = get_split(token)
        if split == "unknown":
            continue

        slots = extract_slots(qa_list)
        evidence = slots.pop("_evidence")

        sample_info = samples_index[token]
        record = {
            "sample_token": token,
            "scene_token": sample_info["scene_token"],
            "scene_name": sample_info["scene_name"],
            "timestamp": sample_info["timestamp"],
            "split": split,
            "semantic_slots": slots,
            "_evidence": evidence,
        }

        results[split].append(record)

        # Accumulate stats
        for group_name, group_slots in slots.items():
            for slot_name, slot_value in group_slots.items():
                full_name = f"{group_name}.{slot_name}"
                slot_stats[full_name][str(slot_value)] += 1

    # ── 5. Save JSONL ──────────────────────────────────────────────────
    for split_name, records in results.items():
        path = os.path.join(args.output_dir, f"{split_name}.jsonl")
        with open(path, "w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  {split_name}.jsonl: {len(records)} samples")

    # ── 6. Compute & save stats ────────────────────────────────────────
    total_samples = sum(len(r) for r in results.values())

    stats_output = {
        "total_samples": total_samples,
        "split_counts": {s: len(r) for s, r in results.items()},
        "slot_distributions": {},
        "coverage": {},
    }

    print(f"\n=== Slot Coverage ===")
    for slot_name, value_counts in sorted(slot_stats.items()):
        dist = dict(value_counts)
        stats_output["slot_distributions"][slot_name] = dist

        # Coverage = fraction of non-default values
        default_values = {"unknown", "none", "0", 0}
        non_default = sum(c for v, c in dist.items() if v not in default_values)
        coverage = non_default / total_samples if total_samples > 0 else 0
        stats_output["coverage"][slot_name] = round(coverage, 4)

        status = "OK" if coverage >= 0.05 else "LOW (< 5%, consider dropping)"
        print(f"  {slot_name:35s}  coverage={coverage:.2%}  {status}")
        for v, c in sorted(dist.items(), key=lambda x: -x[1]):
            print(f"    {v:20s} {c:>8d}  ({c/total_samples:.1%})")

    stats_path = os.path.join(args.output_dir, "slot_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats_output, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Stats saved to: {stats_path}")

    # ── 7. Summary ─────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Step B.2 complete!")
    print(f"  Output dir:    {args.output_dir}")
    print(f"  train.jsonl:   {len(results['train'])} samples")
    print(f"  val.jsonl:     {len(results['val'])} samples")
    print(f"  test.jsonl:    {len(results['test'])} samples")
    print(f"  slot_stats:    {stats_path}")
    print(f"\nNext: run step_b3_quality_report.py for detailed quality analysis")
    print(f"      and manually check ~200 samples per slot for accuracy")


if __name__ == "__main__":
    main()

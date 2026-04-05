#!/usr/bin/env python3
"""
Step B.1 — Build nuScenes ↔ QA Alignment Index
================================================
Runs on the server that has the nuScenes dataset installed.

Requirements:
    pip install nuscenes-devkit

Usage:
    python step_b1_build_index.py \
        --dataroot /path/to/nuscenes \
        --version v1.0-trainval \
        --qa_train /path/to/NuScenes_train_questions.json \
        --qa_val   /path/to/NuScenes_val_questions.json \
        --output   nuscenes_sample_index.json

Output:
    nuscenes_sample_index.json — one JSON file containing:
        {
          "meta": { ... },
          "samples": {
            "<sample_token>": {
              "scene_token": "...",
              "scene_name": "scene-0001",
              "timestamp": 1532402927647951,
              "num_qa": 12,
              "qa_split": "train"
            }, ...
          },
          "scenes": {
            "<scene_token>": {
              "name": "scene-0001",
              "num_samples": 40,
              "num_qa_samples": 38,
              "qa_split": "train"
            }, ...
          },
          "stats": { ... }
        }

Bring this file back and feed it to step_b2_extract_slots.py.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load_qa(path: str) -> dict:
    """Load a nuScenes-QA JSON file."""
    print(f"Loading QA file: {path}")
    with open(path) as f:
        data = json.load(f)
    questions = data["questions"]
    print(f"  → {len(questions)} questions")
    return questions


def main():
    parser = argparse.ArgumentParser(description="Build nuScenes ↔ QA alignment index")
    parser.add_argument("--dataroot", type=str, required=True, help="Path to nuScenes dataset root")
    parser.add_argument("--version", type=str, default="v1.0-trainval", help="nuScenes version")
    parser.add_argument("--qa_train", type=str, required=True, help="Path to NuScenes_train_questions.json")
    parser.add_argument("--qa_val", type=str, required=True, help="Path to NuScenes_val_questions.json")
    parser.add_argument("--output", type=str, default="nuscenes_sample_index.json", help="Output path")
    args = parser.parse_args()

    # ── 1. Load nuScenes metadata ──────────────────────────────────────
    print(f"Loading nuScenes ({args.version}) from {args.dataroot} ...")
    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError:
        print("ERROR: nuscenes-devkit not installed. Run: pip install nuscenes-devkit")
        sys.exit(1)

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)

    # Build sample_token → scene mapping
    token_to_scene = {}
    scene_info = {}

    for scene in nusc.scene:
        scene_token = scene["token"]
        scene_name = scene["name"]
        scene_info[scene_token] = {
            "name": scene_name,
            "num_samples": 0,
            "num_qa_samples": 0,
            "qa_split": None,
            "sample_tokens": [],
        }

        # Walk through all samples in this scene
        sample_token = scene["first_sample_token"]
        while sample_token:
            sample = nusc.get("sample", sample_token)
            token_to_scene[sample_token] = {
                "scene_token": scene_token,
                "scene_name": scene_name,
                "timestamp": sample["timestamp"],
            }
            scene_info[scene_token]["num_samples"] += 1
            scene_info[scene_token]["sample_tokens"].append(sample_token)
            sample_token = sample["next"]

    print(f"  → {len(token_to_scene)} samples across {len(scene_info)} scenes")

    # ── 2. Load QA data ────────────────────────────────────────────────
    qa_train = load_qa(args.qa_train)
    qa_val = load_qa(args.qa_val)

    # Count QAs per sample_token
    qa_count = defaultdict(int)
    qa_split_map = {}  # sample_token → "train" / "val"

    for q in qa_train:
        t = q["sample_token"]
        qa_count[t] += 1
        qa_split_map[t] = "train"
    for q in qa_val:
        t = q["sample_token"]
        qa_count[t] += 1
        qa_split_map[t] = "val"

    all_qa_tokens = set(qa_split_map.keys())
    all_nusc_tokens = set(token_to_scene.keys())

    # ── 3. Alignment validation ────────────────────────────────────────
    matched = all_qa_tokens & all_nusc_tokens
    qa_only = all_qa_tokens - all_nusc_tokens  # in QA but not in nuScenes
    nusc_only = all_nusc_tokens - all_qa_tokens  # in nuScenes but not in QA

    print(f"\n=== Alignment Stats ===")
    print(f"  QA sample_tokens:      {len(all_qa_tokens)}")
    print(f"  nuScenes samples:      {len(all_nusc_tokens)}")
    print(f"  Matched:               {len(matched)}")
    print(f"  QA-only (will drop):   {len(qa_only)}")
    print(f"  nuScenes-only (no QA): {len(nusc_only)}")

    if qa_only:
        print(f"\n  WARNING: {len(qa_only)} QA tokens not found in nuScenes. Examples:")
        for t in list(qa_only)[:5]:
            print(f"    {t}")

    # ── 4. Build output index ──────────────────────────────────────────
    samples_index = {}
    for token in matched:
        info = token_to_scene[token]
        samples_index[token] = {
            "scene_token": info["scene_token"],
            "scene_name": info["scene_name"],
            "timestamp": info["timestamp"],
            "num_qa": qa_count[token],
            "qa_split": qa_split_map[token],
        }
        # Update scene stats
        scene_info[info["scene_token"]]["num_qa_samples"] += 1
        if scene_info[info["scene_token"]]["qa_split"] is None:
            scene_info[info["scene_token"]]["qa_split"] = qa_split_map[token]

    # Scene-level summary (remove sample_tokens list to keep file small)
    scenes_output = {}
    for st, sinfo in scene_info.items():
        scenes_output[st] = {
            "name": sinfo["name"],
            "num_samples": sinfo["num_samples"],
            "num_qa_samples": sinfo["num_qa_samples"],
            "qa_split": sinfo["qa_split"],
        }

    # ── 5. Split stats ─────────────────────────────────────────────────
    train_scenes = [st for st, s in scenes_output.items() if s["qa_split"] == "train"]
    val_scenes = [st for st, s in scenes_output.items() if s["qa_split"] == "val"]
    no_qa_scenes = [st for st, s in scenes_output.items() if s["qa_split"] is None]

    train_samples = sum(1 for s in samples_index.values() if s["qa_split"] == "train")
    val_samples = sum(1 for s in samples_index.values() if s["qa_split"] == "val")

    print(f"\n=== Split Summary ===")
    print(f"  Train scenes: {len(train_scenes)}, samples with QA: {train_samples}")
    print(f"  Val scenes:   {len(val_scenes)}, samples with QA: {val_samples}")
    print(f"  No-QA scenes: {len(no_qa_scenes)}")

    # ── 6. Save ────────────────────────────────────────────────────────
    output = {
        "meta": {
            "nuscenes_version": args.version,
            "nuscenes_dataroot": args.dataroot,
            "qa_train_file": args.qa_train,
            "qa_val_file": args.qa_val,
            "description": "Alignment index mapping nuScenes sample_tokens to scene info and QA counts.",
        },
        "stats": {
            "total_nusc_samples": len(all_nusc_tokens),
            "total_qa_tokens": len(all_qa_tokens),
            "matched": len(matched),
            "qa_only_dropped": len(qa_only),
            "nusc_only_no_qa": len(nusc_only),
            "train_scenes": len(train_scenes),
            "val_scenes": len(val_scenes),
            "train_samples_with_qa": train_samples,
            "val_samples_with_qa": val_samples,
            "dropped_tokens": sorted(list(qa_only))[:100],  # keep first 100 for debugging
        },
        "samples": samples_index,
        "scenes": scenes_output,
    }

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n✓ Saved index to: {args.output}")
    print(f"  File size: {Path(args.output).stat().st_size / 1024:.1f} KB")
    print(f"\nNext step: copy this file back and run step_b2_extract_slots.py")


if __name__ == "__main__":
    main()

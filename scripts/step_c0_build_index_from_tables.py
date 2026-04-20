#!/usr/bin/env python3
"""Build a minimal index.json from nuScenes-like table folders.

Compatible with NuScenesAlpamayoDataset in step_c_nuscenes_dataset.py.

Example:
python scripts/step_c0_build_index_from_tables.py \
  --data_root /home/dataset/nuscenes_bl \
  --output /home/alpamayo/scripts/nuscenes_bl_index.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def find_table_dirs(data_root: Path) -> list[Path]:
    dirs = sorted(data_root.glob("_processed_nuscenes_seq*/bev_*_nuscenes"))
    if dirs:
        return dirs
    if (data_root / "sample.json").exists() and (data_root / "scene.json").exists():
        return [data_root]
    return []


def build_for_dir(table_dir: Path, split: str):
    with (table_dir / "scene.json").open("r", encoding="utf-8") as f:
        scenes = json.load(f)
    with (table_dir / "sample.json").open("r", encoding="utf-8") as f:
        samples = json.load(f)

    scene_map = {}
    for s in scenes:
        token = s["token"]
        scene_map[token] = {
            "name": s.get("name", token),
            "qa_split": split,
        }

    sample_map = {}
    for smp in samples:
        token = smp["token"]
        sample_map[token] = {
            "scene_token": smp["scene_token"],
            "timestamp": int(smp["timestamp"]),
            "qa_split": split,
        }

    return scene_map, sample_map


def main():
    ap = argparse.ArgumentParser(description="Build minimal index from table folders")
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    args = ap.parse_args()

    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(data_root)

    table_dirs = find_table_dirs(data_root)
    if not table_dirs:
        raise RuntimeError("No table dirs found")

    scenes_all = {}
    samples_all = {}

    for d in table_dirs:
        for req in ["scene.json", "sample.json"]:
            if not (d / req).exists():
                raise RuntimeError(f"Missing {req} in {d}")
        sc, sm = build_for_dir(d, args.split)
        scenes_all.update(sc)
        samples_all.update(sm)

    out_obj = {
        "meta": {
            "source": str(data_root),
            "type": "minimal_nuscenes_like_index",
            "split": args.split,
            "num_scenes": len(scenes_all),
            "num_samples": len(samples_all),
        },
        "scenes": scenes_all,
        "samples": samples_all,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 88)
    print("Index build summary")
    print("=" * 88)
    print(f"table_dirs: {len(table_dirs)}")
    print(f"scenes: {len(scenes_all)}")
    print(f"samples: {len(samples_all)}")
    print(f"output: {out}")


if __name__ == "__main__":
    main()

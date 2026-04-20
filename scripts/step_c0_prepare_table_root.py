#!/usr/bin/env python3
"""Merge nuScenes-like table folders into dataroot/v1.0-trainval.

Why:
  nuscenes-devkit requires <dataroot>/<version> (default version=v1.0-trainval)
  to contain standard json tables. Your converted data stores tables under:
    _processed_nuscenes_seqXXXX/bev_*_nuscenes/

This script concatenates + deduplicates tables by token and writes:
  <data_root>/v1.0-trainval/*.json

Extra patch:
  For map table, it also fixes map mask filename and copies mask images to
  <data_root>/<mask_name> (e.g. /data_root/00.png), so NuScenes init won't fail.

Usage:
  python scripts/step_c0_prepare_table_root.py \
    --data_root /home/zyc/data-mnt/datasets/nuscenes_bl
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

TABLES = [
    "category",
    "attribute",
    "visibility",
    "instance",
    "sensor",
    "calibrated_sensor",
    "ego_pose",
    "log",
    "scene",
    "sample",
    "sample_data",
    "sample_annotation",
    "map",
]


def find_table_dirs(data_root: Path) -> list[Path]:
    dirs = sorted(data_root.glob("_processed_nuscenes_seq*/bev_*_nuscenes"))
    if dirs:
        return dirs
    return []


def load_table(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, list):
        raise ValueError(f"{path} is not a list")
    return obj


def dedup_by_token(rows: list[dict]) -> list[dict]:
    out = []
    seen = set()
    for r in rows:
        tok = r.get("token")
        if tok is None:
            out.append(r)
            continue
        if tok in seen:
            continue
        seen.add(tok)
        out.append(r)
    return out


def _normalize_path_str(p: str) -> str:
    return p.replace("\\", "/")


def _candidate_sources_for_mask(mask_name: str, src_dirs: list[Path], data_root: Path) -> list[Path]:
    cands: list[Path] = []

    # Preferred: exact mask_name in each table dir
    for d in src_dirs:
        cands.append(d / mask_name)

    # Also try anywhere under data_root with same basename
    for p in data_root.rglob(mask_name):
        cands.append(p)

    # If still not found and mask_name isn't 00.png, try fallback 00.png
    if mask_name != "00.png":
        for d in src_dirs:
            cands.append(d / "00.png")
        for p in data_root.rglob("00.png"):
            cands.append(p)

    # Dedup while preserving order
    seen = set()
    uniq = []
    for p in cands:
        sp = str(p)
        if sp in seen:
            continue
        seen.add(sp)
        uniq.append(p)
    return uniq


def patch_map_rows_and_copy_masks(rows: list[dict], src_dirs: list[Path], data_root: Path) -> tuple[list[dict], int, int]:
    """Patch map filename to basename and copy mask into data_root.

    Returns: (patched_rows, copied_count, missing_count)
    """
    copied = 0
    missing = 0

    for r in rows:
        raw_name = r.get("filename", "")
        if not isinstance(raw_name, str) or not raw_name:
            raw_name = "00.png"

        norm = _normalize_path_str(raw_name)
        mask_name = Path(norm).name if Path(norm).name else "00.png"

        # NuScenes expects dataroot / map_record['filename']
        r["filename"] = mask_name

        dst = data_root / mask_name
        if dst.exists():
            continue

        found_src = None
        for cand in _candidate_sources_for_mask(mask_name, src_dirs, data_root):
            if cand.exists() and cand.is_file():
                found_src = cand
                break

        if found_src is None:
            missing += 1
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found_src, dst)
        copied += 1

    return rows, copied, missing


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare dataroot/v1.0-trainval")
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--output_version", type=str, default="v1.0-trainval")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(data_root)

    src_dirs = find_table_dirs(data_root)
    if not src_dirs:
        raise RuntimeError("No source table dirs found")

    out_dir = data_root / args.output_version
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Preparing nuScenes table root")
    print("=" * 88)
    print(f"source dirs: {len(src_dirs)}")
    print(f"output dir:  {out_dir}")

    for t in TABLES:
        merged = []
        missing_count = 0
        for d in src_dirs:
            p = d / f"{t}.json"
            if not p.exists():
                missing_count += 1
                continue
            merged.extend(load_table(p))

        deduped = dedup_by_token(merged)

        # Patch map filename and ensure mask image exists at data_root/<filename>
        if t == "map":
            deduped, copied_masks, missing_masks = patch_map_rows_and_copy_masks(
                deduped, src_dirs, data_root
            )
        else:
            copied_masks, missing_masks = 0, 0

        out_path = out_dir / f"{t}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(deduped, f, ensure_ascii=False, indent=2)

        extra = ""
        if t == "map":
            extra = f" copied_masks={copied_masks} missing_masks={missing_masks}"

        print(
            f"{t:18s} merged={len(merged):6d} deduped={len(deduped):6d} "
            f"missing_in_dirs={missing_count}{extra}"
        )

    print("-" * 88)
    print("Done. You can now use:")
    print(f"  --nuscenes_root {data_root}")
    print("  (version stays default: v1.0-trainval)")


if __name__ == "__main__":
    main()

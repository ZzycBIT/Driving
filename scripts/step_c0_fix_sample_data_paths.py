#!/usr/bin/env python3
"""Batch-fix absolute filenames in sample_data.json to Linux paths.

Example:
  python scripts/step_c0_fix_sample_data_paths.py \
    --data_root /home/dataset/nuscenes_bl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def find_table_dirs(data_root: Path) -> list[Path]:
    dirs = sorted(data_root.glob("_processed_nuscenes_seq*/bev_*_nuscenes"))
    if dirs:
        return dirs
    if (data_root / "sample_data.json").exists():
        return [data_root]
    return []


def convert_filename(old_name: str, data_root: Path) -> tuple[str, bool]:
    """Return (new_name, changed)."""
    normalized = old_name.replace("\\", "/")
    idx = normalized.find("bev_date_")
    if idx >= 0:
        rel = normalized[idx:]
        return str((data_root / rel).as_posix()), True

    # Already relative path under bev_date_...
    if normalized.startswith("bev_date_"):
        return str((data_root / normalized).as_posix()), True

    # Already an absolute Linux path; keep as-is.
    if normalized.startswith("/"):
        return normalized, False

    # Unknown format, keep unchanged.
    return old_name, False


def process_one(sample_data_path: Path, data_root: Path, dry_run: bool) -> dict:
    with sample_data_path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    changed = 0
    missing = 0

    for r in records:
        old_name = r.get("filename")
        if not isinstance(old_name, str):
            continue

        new_name, is_changed = convert_filename(old_name, data_root)
        if is_changed and new_name != old_name:
            changed += 1
            r["filename"] = new_name

        check_path = Path(r["filename"].replace("\\", "/"))
        if not check_path.exists():
            missing += 1

    backup_path = sample_data_path.with_suffix(".json.bak")
    if not dry_run:
        if not backup_path.exists():
            backup_path.write_text(sample_data_path.read_text(encoding="utf-8"), encoding="utf-8")
        with sample_data_path.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

    return {
        "file": str(sample_data_path),
        "records": len(records),
        "changed": changed,
        "missing_after_fix": missing,
        "backup": str(backup_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fix sample_data.json absolute paths")
    parser.add_argument("--data_root", type=str, required=True, help="e.g. /home/dataset/nuscenes_bl")
    parser.add_argument("--dry_run", action="store_true", help="Only report, do not write")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"data_root not found: {data_root}")

    table_dirs = find_table_dirs(data_root)
    if not table_dirs:
        raise RuntimeError("No nuScenes table dirs found")

    all_reports = []
    total_changed = 0

    for d in table_dirs:
        sample_data_path = d / "sample_data.json"
        if not sample_data_path.exists():
            continue
        rep = process_one(sample_data_path, data_root, args.dry_run)
        all_reports.append(rep)
        total_changed += rep["changed"]

    print("=" * 90)
    print("Path fix summary")
    print("=" * 90)
    for r in all_reports:
        print(f"{r['file']}")
        print(
            f"  records={r['records']}, changed={r['changed']}, "
            f"missing_after_fix={r['missing_after_fix']}"
        )
        print(f"  backup={r['backup']}")
    print("-" * 90)
    print(f"Total changed filenames: {total_changed}")
    print("Dry run" if args.dry_run else "Written")


if __name__ == "__main__":
    main()

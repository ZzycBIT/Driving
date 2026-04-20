#!/usr/bin/env python3
"""Rebuild ego_pose.json from localization.csv by timestamp interpolation.

Example:
  python scripts/step_c0_rebuild_ego_pose_from_localization.py \
    --data_root /home/dataset/nuscenes_bl \
    --loc_csv /home/dataset/nuscenes_bl/localzation/localization.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

EARTH_R = 6378137.0


def find_table_dirs(data_root: Path) -> list[Path]:
    dirs = sorted(data_root.glob("_processed_nuscenes_seq*/bev_*_nuscenes"))
    if dirs:
        return dirs
    if (data_root / "ego_pose.json").exists():
        return [data_root]
    return []


def load_localization(csv_path: Path):
    ts, lat, lon, alt, heading = [], [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts.append(float(row["timestamp_s"]))
            lat.append(float(row["lat"]))
            lon.append(float(row["lon"]))
            alt.append(float(row["alt"]))
            heading.append(float(row["heading"]))

    ts = np.asarray(ts, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    alt = np.asarray(alt, dtype=np.float64)
    heading = np.asarray(heading, dtype=np.float64)

    sort_idx = np.argsort(ts)
    ts = ts[sort_idx]
    lat = lat[sort_idx]
    lon = lon[sort_idx]
    alt = alt[sort_idx]
    heading = heading[sort_idx]

    t_us = ts * 1e6

    lat0 = math.radians(lat[0])
    lon0 = math.radians(lon[0])
    alt0 = alt[0]

    lat_r = np.radians(lat)
    lon_r = np.radians(lon)

    x_east = (lon_r - lon0) * math.cos(lat0) * EARTH_R
    y_north = (lat_r - lat0) * EARTH_R
    z_up = alt - alt0

    # Heading (deg, clockwise from North) -> yaw (rad, CCW from +x East)
    yaw = np.radians(90.0 - heading)
    yaw_unwrapped = np.unwrap(yaw)

    return {
        "t_us": t_us,
        "x": x_east,
        "y": y_north,
        "z": z_up,
        "yaw": yaw_unwrapped,
        "time_min_us": float(t_us.min()),
        "time_max_us": float(t_us.max()),
    }


def interp_pose(ts_us: np.ndarray, loc: dict):
    x = np.interp(ts_us, loc["t_us"], loc["x"])
    y = np.interp(ts_us, loc["t_us"], loc["y"])
    z = np.interp(ts_us, loc["t_us"], loc["z"])
    yaw = np.interp(ts_us, loc["t_us"], loc["yaw"])
    return x, y, z, yaw


def yaw_to_quat_wxyz(yaw: float):
    half = 0.5 * yaw
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def process_one_ego_pose(ego_path: Path, loc: dict, dry_run: bool):
    with ego_path.open("r", encoding="utf-8") as f:
        poses = json.load(f)

    ts_us = np.asarray([float(p["timestamp"]) for p in poses], dtype=np.float64)

    out_of_range = int(np.sum((ts_us < loc["time_min_us"]) | (ts_us > loc["time_max_us"])))

    x, y, z, yaw = interp_pose(ts_us, loc)

    for i, p in enumerate(poses):
        p["translation"] = [float(x[i]), float(y[i]), float(z[i])]
        p["rotation"] = yaw_to_quat_wxyz(float(yaw[i]))

    backup_path = ego_path.with_suffix(".json.bak")
    if not dry_run:
        if not backup_path.exists():
            backup_path.write_text(ego_path.read_text(encoding="utf-8"), encoding="utf-8")
        with ego_path.open("w", encoding="utf-8") as f:
            json.dump(poses, f, ensure_ascii=False, indent=2)

    return {
        "file": str(ego_path),
        "num_records": len(poses),
        "out_of_range_timestamps": out_of_range,
        "backup": str(backup_path),
        "motion_total_m": float(np.sum(np.linalg.norm(np.diff(np.stack([x, y, z], axis=1), axis=0), axis=1))) if len(poses) > 1 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild ego_pose.json from localization.csv")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--loc_csv", type=str, required=True)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    loc_csv = Path(args.loc_csv)

    if not data_root.exists():
        raise FileNotFoundError(data_root)
    if not loc_csv.exists():
        raise FileNotFoundError(loc_csv)

    table_dirs = find_table_dirs(data_root)
    if not table_dirs:
        raise RuntimeError("No nuScenes table dirs found")

    loc = load_localization(loc_csv)

    reports = []
    for d in table_dirs:
        ego_path = d / "ego_pose.json"
        if not ego_path.exists():
            continue
        reports.append(process_one_ego_pose(ego_path, loc, args.dry_run))

    print("=" * 90)
    print("ego_pose rebuild summary")
    print("=" * 90)
    print(f"localization range(us): [{loc['time_min_us']:.0f}, {loc['time_max_us']:.0f}]")
    for r in reports:
        print(r["file"])
        print(
            f"  records={r['num_records']}, out_of_range={r['out_of_range_timestamps']}, "
            f"motion_total_m={r['motion_total_m']:.3f}"
        )
        print(f"  backup={r['backup']}")
    print("-" * 90)
    print("Dry run" if args.dry_run else "Written")


if __name__ == "__main__":
    main()

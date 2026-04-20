#!/usr/bin/env python3
"""Self-check nuScenes-like dataset before Alpamayo eval."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np

REQ_FILES = ["sensor.json", "calibrated_sensor.json", "sample.json", "sample_data.json", "ego_pose.json"]
REQ_CHANNELS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "LIDAR_TOP"]


def q_to_R(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError("bad quat shape")
    n = np.linalg.norm(q)
    if n < 1e-12:
        raise ValueError("zero quat")
    w, x, y, z = q / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def load_list(p: Path):
    with p.open("r", encoding="utf-8") as f:
        x = json.load(f)
    if not isinstance(x, list):
        raise ValueError(f"{p} is not list")
    return x


def hz_from_us(ts):
    ts = np.unique(np.sort(np.asarray(ts, dtype=np.int64)))
    if len(ts) < 2:
        return None
    dt = np.diff(ts)
    med = float(np.median(dt))
    if med <= 0:
        return None
    return 1e6 / med


def find_seq_dirs(root: Path):
    x = sorted(root.glob("_processed_nuscenes_seq*/bev_*_nuscenes"))
    if x:
        return x
    if (root / "sample.json").exists() and (root / "sample_data.json").exists():
        return [root]
    return []


def check_one(seq: Path):
    errs, warns, info = [], [], {}

    for n in REQ_FILES:
        if not (seq / n).exists():
            errs.append(f"missing file: {n}")
    if errs:
        return {"sequence_path": str(seq), "status": "failed", "errors": errs, "warnings": warns, "info": info}

    sensor = load_list(seq / "sensor.json")
    cals = load_list(seq / "calibrated_sensor.json")
    sample = load_list(seq / "sample.json")
    sdata = load_list(seq / "sample_data.json")
    eposes = load_list(seq / "ego_pose.json")

    info["num_records"] = {"sensor": len(sensor), "calibrated_sensor": len(cals), "sample": len(sample), "sample_data": len(sdata), "ego_pose": len(eposes)}

    channels = sorted({r.get("channel") for r in sensor if r.get("channel") is not None})
    info["channels"] = channels
    for ch in REQ_CHANNELS:
        if ch not in channels:
            errs.append(f"required channel missing: {ch}")

    sample_hz = hz_from_us([r["timestamp"] for r in sample if "timestamp" in r])
    info["sample_freq_hz"] = sample_hz
    if sample_hz is None:
        warns.append("cannot infer sample frequency")
    else:
        if sample_hz < 5.0:
            warns.append(f"low sample frequency: {sample_hz:.3f}Hz (current scripts default 10Hz)")
        if sample_hz > 30.0:
            warns.append(f"high sample frequency: {sample_hz:.3f}Hz")

    ch_freq = {}
    by_ch = {}
    for r in sdata:
        ch, ts = r.get("channel"), r.get("timestamp")
        if ch is not None and ts is not None:
            by_ch.setdefault(ch, []).append(int(ts))
    for ch, ts in by_ch.items():
        h = hz_from_us(ts)
        if h is not None:
            ch_freq[ch] = h
    info["channel_freq_hz"] = ch_freq

    xyz = np.array([r.get("translation", [np.nan, np.nan, np.nan]) for r in eposes], dtype=np.float64)
    if xyz.size == 0:
        errs.append("ego_pose has no translation")
    else:
        d = np.linalg.norm(np.diff(xyz, axis=0), axis=1) if len(xyz) > 1 else np.array([])
        total = float(np.nansum(d))
        info["ego_motion"] = {
            "total_distance_m": total,
            "median_step_m": float(np.nanmedian(d)) if d.size else 0.0,
            "max_step_m": float(np.nanmax(d)) if d.size else 0.0,
            "xyz_std": np.nanstd(xyz, axis=0).tolist(),
        }
        if np.nanmax(np.abs(xyz)) < 1e-6 and np.nanstd(xyz) < 1e-6:
            errs.append("ego_pose translation appears all-zero/static")
        elif total < 1.0:
            warns.append(f"ego total motion very small: {total:.3f}m")

        ets = np.array([r.get("timestamp", 0) for r in eposes], dtype=np.int64)
        if len(ets) > 1 and d.size == len(ets) - 1:
            dt = np.diff(np.sort(ets)).astype(np.float64) / 1e6
            dt = np.clip(dt, 1e-6, None)
            vmax = float(np.nanmax(d / dt))
            info["ego_motion"]["max_speed_mps"] = vmax
            if vmax > 60:
                warns.append(f"ego max speed unusually high: {vmax:.2f}m/s")

    quats = [r.get("rotation") for r in eposes if isinstance(r.get("rotation"), list)]
    bad_norm, bad_det = 0, 0
    for q in quats:
        try:
            n = float(np.linalg.norm(np.asarray(q, dtype=np.float64)))
            if not (0.9 <= n <= 1.1):
                bad_norm += 1
            det = float(np.linalg.det(q_to_R(q)))
            if abs(det - 1.0) > 1e-2:
                bad_det += 1
        except Exception:
            bad_norm += 1
    info["quat_check"] = {"count": len(quats), "bad_norm": bad_norm, "bad_det": bad_det}
    if bad_norm > 0:
        warns.append(f"bad quaternion norm count: {bad_norm}/{len(quats)}")
    if bad_det > 0:
        warns.append(f"rotation det!=1 count: {bad_det}/{len(quats)}")

    lidar_sensor_tokens = {r["token"] for r in sensor if r.get("channel") == "LIDAR_TOP" and "token" in r}
    lidar_cals = [c for c in cals if c.get("sensor_token") in lidar_sensor_tokens]
    if not lidar_cals:
        errs.append("no calibrated_sensor for LIDAR_TOP")
    else:
        xs, ys, zs = [], [], []
        for c in lidar_cals:
            q = c.get("rotation")
            if not isinstance(q, list) or len(q) != 4:
                continue
            try:
                R = q_to_R(q)
                xs.append(R @ np.array([1.0, 0.0, 0.0]))
                ys.append(R @ np.array([0.0, 1.0, 0.0]))
                zs.append(R @ np.array([0.0, 0.0, 1.0]))
            except Exception:
                pass
        if not xs:
            errs.append("invalid LIDAR_TOP rotations")
        else:
            x, y, z = np.median(np.stack(xs), axis=0), np.median(np.stack(ys), axis=0), np.median(np.stack(zs), axis=0)
            info["lidar_axes_in_ego_median"] = {"x_axis": x.tolist(), "y_axis": y.tolist(), "z_axis": z.tolist()}
            if z[2] < 0.5:
                warns.append("lidar z-axis not pointing up strongly (z<0.5)")
            if float(np.dot(np.cross(x, y), z)) < 0:
                warns.append("lidar axes appear left-handed")

    status = "ok" if not errs else "failed"
    return {"sequence_path": str(seq), "status": status, "errors": errs, "warnings": warns, "info": info}


def summarize(reports):
    sf = [r["info"].get("sample_freq_hz") for r in reports if isinstance(r["info"].get("sample_freq_hz"), (int, float))]
    return {
        "total_sequences": len(reports),
        "failed_sequences": sum(1 for r in reports if r["status"] != "ok"),
        "sequences_with_warnings": sum(1 for r in reports if r["warnings"]),
        "sample_freq_hz_median": float(median(sf)) if sf else None,
        "ready_for_eval": all(r["status"] == "ok" for r in reports),
    }


def print_report(reports, summary):
    print("=" * 88)
    print("nuScenes-like dataset self-check")
    print("=" * 88)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("-" * 88)
    for i, r in enumerate(reports, 1):
        print(f"[{i}] {r['sequence_path']}")
        print(f"    status: {r['status']}")
        sf = r["info"].get("sample_freq_hz")
        if isinstance(sf, (int, float)):
            print(f"    sample_freq_hz: {sf:.3f}")
        em = r["info"].get("ego_motion", {})
        if em:
            print(f"    ego_motion: total={em.get('total_distance_m', 0):.3f}m, max_speed={em.get('max_speed_mps', 0):.3f}m/s")
        if r["errors"]:
            print("    errors:")
            for e in r["errors"]:
                print(f"      - {e}")
        if r["warnings"]:
            print("    warnings:")
            for w in r["warnings"]:
                print(f"      - {w}")
        print()


def main():
    ap = argparse.ArgumentParser(description="Self-check nuScenes-like dataset")
    ap.add_argument("--data_root", required=True, type=str)
    ap.add_argument("--max_sequences", default=0, type=int, help="0 means all")
    ap.add_argument("--json_out", default="", type=str)
    args = ap.parse_args()

    root = Path(args.data_root)
    if not root.exists():
        raise FileNotFoundError(root)
    seqs = find_seq_dirs(root)
    if not seqs:
        raise RuntimeError("No sequence dirs found: expected _processed_nuscenes_seq*/bev_*_nuscenes")
    if args.max_sequences > 0:
        seqs = seqs[:args.max_sequences]

    reports = [check_one(s) for s in seqs]
    summary = summarize(reports)
    print_report(reports, summary)

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "reports": reports}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON report saved: {out}")


if __name__ == "__main__":
    main()

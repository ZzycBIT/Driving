#!/usr/bin/env python3
"""
Step B.3 — Quality Report & Sampling for Human Verification
=============================================================
Reads the JSONL files from step_b2 and produces:
  1. A comprehensive quality report (Markdown)
  2. Per-slot random samples (JSON) for manual accuracy checking

Usage:
    python step_b3_quality_report.py \
        --input_dir data/structured \
        --output_dir data/structured/quality \
        --samples_per_slot 200
"""

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: str) -> list[dict]:
    """Load a JSONL file."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def flatten_slots(record: dict) -> dict[str, str]:
    """Flatten nested semantic_slots into 'group.slot' keys."""
    flat = {}
    slots = record.get("semantic_slots", {})
    for group_name, group in slots.items():
        for slot_name, value in group.items():
            flat[f"{group_name}.{slot_name}"] = str(value)
    return flat


def main():
    parser = argparse.ArgumentParser(description="Quality report for extracted slots")
    parser.add_argument("--input_dir", type=str, default="data/structured")
    parser.add_argument("--output_dir", type=str, default="data/structured/quality")
    parser.add_argument("--samples_per_slot", type=int, default=200,
                        help="Number of random non-default samples to export per slot")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rng = random.Random(args.seed)

    # ── 1. Load all splits ─────────────────────────────────────────────
    all_records = []
    for split in ["train", "val", "test"]:
        path = os.path.join(args.input_dir, f"{split}.jsonl")
        if os.path.exists(path):
            records = load_jsonl(path)
            print(f"Loaded {split}: {len(records)} samples")
            all_records.extend(records)

    if not all_records:
        print("ERROR: No JSONL files found. Run step_b2 first.")
        return

    print(f"Total: {len(all_records)} samples\n")

    # ── 2. Compute per-slot statistics ─────────────────────────────────
    DEFAULT_VALUES = {"unknown", "none", "0"}

    slot_values = defaultdict(list)  # slot_name → list of values
    for rec in all_records:
        flat = flatten_slots(rec)
        for slot, val in flat.items():
            slot_values[slot].append(val)

    # ── 3. Build report ────────────────────────────────────────────────
    report_lines = [
        "# Step B — Semantic Slot Quality Report",
        "",
        f"**Total samples:** {len(all_records)}",
        "",
        "## Slot Coverage Summary",
        "",
        "| Slot | Coverage | Non-default | Total | Status |",
        "|------|----------|-------------|-------|--------|",
    ]

    slot_details = {}
    for slot_name in sorted(slot_values.keys()):
        values = slot_values[slot_name]
        total = len(values)
        counter = Counter(values)
        non_default = sum(c for v, c in counter.items() if v not in DEFAULT_VALUES)
        coverage = non_default / total if total > 0 else 0
        status = "OK" if coverage >= 0.05 else "DROP (< 5%)"

        report_lines.append(
            f"| `{slot_name}` | {coverage:.1%} | {non_default} | {total} | {status} |"
        )
        slot_details[slot_name] = {
            "coverage": coverage,
            "non_default": non_default,
            "total": total,
            "distribution": dict(counter),
            "status": "ok" if coverage >= 0.05 else "drop",
        }

    report_lines.extend([
        "",
        "## Per-Slot Value Distribution",
        "",
    ])

    for slot_name, details in sorted(slot_details.items()):
        report_lines.append(f"### `{slot_name}` (coverage: {details['coverage']:.1%})")
        report_lines.append("")
        report_lines.append("| Value | Count | Percentage |")
        report_lines.append("|-------|-------|------------|")
        for val, count in sorted(details["distribution"].items(), key=lambda x: -x[1]):
            pct = count / details["total"]
            marker = " **(default)**" if val in DEFAULT_VALUES else ""
            report_lines.append(f"| `{val}` | {count} | {pct:.1%}{marker} |")
        report_lines.append("")

    # ── 4. Evidence quality stats ──────────────────────────────────────
    report_lines.extend([
        "## Evidence Quality",
        "",
        "Statistics on the QA evidence used for extraction:",
        "",
    ])

    num_qa_list = [rec.get("_evidence", {}).get("num_qa", 0) for rec in all_records]
    ego_yes_list = [rec.get("_evidence", {}).get("num_ego_centric_yes", 0) for rec in all_records]
    front_list = [rec.get("_evidence", {}).get("num_objects_front", 0) for rec in all_records]

    def _stats(lst):
        if not lst:
            return "N/A"
        s = sorted(lst)
        n = len(s)
        return f"min={s[0]}, median={s[n//2]}, mean={sum(s)/n:.1f}, max={s[-1]}"

    report_lines.extend([
        f"- **QAs per sample:** {_stats(num_qa_list)}",
        f"- **Ego-centric 'yes' per sample:** {_stats(ego_yes_list)}",
        f"- **Objects in front per sample:** {_stats(front_list)}",
        "",
    ])

    # ── 5. Recommendations ─────────────────────────────────────────────
    drop_slots = [s for s, d in slot_details.items() if d["status"] == "drop"]
    keep_slots = [s for s, d in slot_details.items() if d["status"] == "ok"]

    report_lines.extend([
        "## Recommendations",
        "",
        f"**Keep ({len(keep_slots)} slots):** " + ", ".join(f"`{s}`" for s in keep_slots),
        "",
        f"**Drop ({len(drop_slots)} slots, coverage < 5%):** " + ", ".join(f"`{s}`" for s in drop_slots),
        "",
        "Per train.md guidance: \"如果某槽位 coverage < 5%：先删掉，别让模型学不到还引噪声\"",
        "",
        "## Manual Accuracy Check",
        "",
        f"Random samples exported to `{args.output_dir}/samples_*.json`.",
        "For each slot, {args.samples_per_slot} non-default samples are provided.",
        "Please manually verify and record accuracy.",
        "",
    ])

    # Save report
    report_path = os.path.join(args.output_dir, "quality_report.md")
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    print(f"✓ Report saved to: {report_path}")

    # ── 6. Export random samples for manual checking ───────────────────
    # For each slot, pick N non-default samples and include their QA evidence
    for slot_name in sorted(slot_values.keys()):
        non_default_records = []
        for rec in all_records:
            flat = flatten_slots(rec)
            val = flat.get(slot_name, "unknown")
            if val not in DEFAULT_VALUES:
                non_default_records.append({
                    "sample_token": rec["sample_token"],
                    "scene_name": rec["scene_name"],
                    "slot_value": val,
                    "all_slots": rec["semantic_slots"],
                    "evidence": rec.get("_evidence", {}),
                })

        rng.shuffle(non_default_records)
        samples = non_default_records[:args.samples_per_slot]

        sample_path = os.path.join(
            args.output_dir,
            f"samples_{slot_name.replace('.', '_')}.json"
        )
        with open(sample_path, "w") as f:
            json.dump({
                "slot": slot_name,
                "num_sampled": len(samples),
                "num_total_non_default": len(non_default_records),
                "instructions": (
                    "For each sample below, verify if the extracted slot_value is correct "
                    "by checking against the nuScenes visualization or annotations. "
                    "Mark each as 'correct' or 'incorrect' and note the reason."
                ),
                "samples": samples,
            }, f, indent=2, ensure_ascii=False)

        print(f"  Samples for {slot_name}: {len(samples)} exported")

    # ── 7. Save structured stats ───────────────────────────────────────
    summary_path = os.path.join(args.output_dir, "quality_summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "total_samples": len(all_records),
            "slots": slot_details,
            "drop_recommendations": drop_slots,
            "keep_recommendations": keep_slots,
        }, f, indent=2, ensure_ascii=False)
    print(f"✓ Summary saved to: {summary_path}")

    print(f"\nDone! Review {report_path} for the full report.")


if __name__ == "__main__":
    main()

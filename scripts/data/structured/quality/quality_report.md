# Step B — Semantic Slot Quality Report

**Total samples:** 34117

## Slot Coverage Summary

| Slot | Coverage | Non-default | Total | Status |
|------|----------|-------------|-------|--------|
| `interaction.focus_object_type` | 58.0% | 19775 | 34117 | OK |
| `interaction.focus_relation` | 58.0% | 19775 | 34117 | OK |
| `interaction.has_vru_risk` | 8.2% | 2794 | 34117 | OK |
| `lane.lane_intent` | 0.0% | 0 | 34117 | DROP (< 5%) |
| `rule.speed_intent` | 31.2% | 10644 | 34117 | OK |
| `rule.stop_required` | 8.6% | 2924 | 34117 | OK |
| `rule.traffic_light` | 0.0% | 0 | 34117 | DROP (< 5%) |
| `rule.yield_required` | 14.5% | 4960 | 34117 | OK |

## Per-Slot Value Distribution

### `interaction.focus_object_type` (coverage: 58.0%)

| Value | Count | Percentage |
|-------|-------|------------|
| `none` | 14342 | 42.0% **(default)** |
| `car` | 10744 | 31.5% |
| `ped` | 6473 | 19.0% |
| `cyc` | 2558 | 7.5% |

### `interaction.focus_relation` (coverage: 58.0%)

| Value | Count | Percentage |
|-------|-------|------------|
| `unknown` | 14342 | 42.0% **(default)** |
| `front` | 13375 | 39.2% |
| `back` | 6400 | 18.8% |

### `interaction.has_vru_risk` (coverage: 8.2%)

| Value | Count | Percentage |
|-------|-------|------------|
| `0` | 31323 | 91.8% **(default)** |
| `1` | 2794 | 8.2% |

### `lane.lane_intent` (coverage: 0.0%)

| Value | Count | Percentage |
|-------|-------|------------|
| `unknown` | 34117 | 100.0% **(default)** |

### `rule.speed_intent` (coverage: 31.2%)

| Value | Count | Percentage |
|-------|-------|------------|
| `unknown` | 23473 | 68.8% **(default)** |
| `keep` | 6318 | 18.5% |
| `slow_down` | 4326 | 12.7% |

### `rule.stop_required` (coverage: 8.6%)

| Value | Count | Percentage |
|-------|-------|------------|
| `0` | 31193 | 91.4% **(default)** |
| `1` | 2924 | 8.6% |

### `rule.traffic_light` (coverage: 0.0%)

| Value | Count | Percentage |
|-------|-------|------------|
| `unknown` | 34117 | 100.0% **(default)** |

### `rule.yield_required` (coverage: 14.5%)

| Value | Count | Percentage |
|-------|-------|------------|
| `0` | 29157 | 85.5% **(default)** |
| `1` | 4960 | 14.5% |

## Evidence Quality

Statistics on the QA evidence used for extraction:

- **QAs per sample:** min=1, median=13, mean=13.5, max=34
- **Ego-centric 'yes' per sample:** min=0, median=0, mean=0.6, max=4
- **Objects in front per sample:** min=0, median=0, mean=0.6, max=7

## Recommendations

**Keep (6 slots):** `interaction.focus_object_type`, `interaction.focus_relation`, `interaction.has_vru_risk`, `rule.speed_intent`, `rule.stop_required`, `rule.yield_required`

**Drop (2 slots, coverage < 5%):** `lane.lane_intent`, `rule.traffic_light`

Per train.md guidance: "如果某槽位 coverage < 5%：先删掉，别让模型学不到还引噪声"

## Manual Accuracy Check

Random samples exported to `data/structured/quality/samples_*.json`.
For each slot, {args.samples_per_slot} non-default samples are provided.
Please manually verify and record accuracy.

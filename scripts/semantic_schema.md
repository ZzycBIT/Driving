# Semantic Slot Schema (Step B.3)

Version: 1.0
Date: 2026-02-15

## Overview

Structured semantic slots extracted from nuScenes-QA, designed as conditional inputs for the Alpamayo-R1 trajectory prediction model. Each slot is a categorical variable with a fixed, small value set.

**Design principles:**
- Minimal viable set — only slots with sufficient coverage (≥ 5%)
- Rule/keyword extraction first (no LLM dependency)
- Each slot has a safe default ("unknown" / 0) for missing data

---

## Slot Definitions

### Group 1: Rule (Traffic Rules & Regulations)

| Slot | Type | Values | Default | Description |
|------|------|--------|---------|-------------|
| `traffic_light` | string | red, yellow, green, unknown | unknown | Traffic light state relevant to ego lane. **NOTE: Cannot be extracted from nuScenes-QA (0% coverage). Requires separate data source or manual annotation. DROPPED in v1.0.** |
| `stop_required` | int | 0, 1 | 0 | Whether ego must stop (inferred from stopped/parked objects directly in front). |
| `speed_intent` | string | keep, slow_down, accelerate, unknown | unknown | Intended speed behavior. Inferred from obstacle presence and status in front. |
| `yield_required` | int | 0, 1 | 0 | Whether ego must yield (inferred from VRU presence in ego's path). |

### Group 2: Interaction (Object Interactions)

| Slot | Type | Values | Default | Description |
|------|------|--------|---------|-------------|
| `focus_object_type` | string | car, ped, cyc, none | none | Type of the most safety-critical object. Priority: ped > cyc > car. "car" includes truck, bus, construction vehicle, trailer. "cyc" includes bicycle and motorcycle. |
| `focus_relation` | string | front, back, left, right, unknown | unknown | Spatial relation of the focus object to ego vehicle. "front" includes front-left and front-right. |
| `has_vru_risk` | int | 0, 1 | 0 | Whether a moving Vulnerable Road User (pedestrian, bicycle, motorcycle) is detected near ego. |

### Group 3: Lane (Lateral Intent)

| Slot | Type | Values | Default | Description |
|------|------|--------|---------|-------------|
| `lane_intent` | string | keep, left_change, right_change, unknown | unknown | Lane-change intent. **NOTE: Cannot be extracted from nuScenes-QA (0% coverage). Requires map/trajectory analysis. DROPPED in v1.0.** |

---

## Extraction Rules (v1.0 — Keyword/Regex)

### `has_vru_risk`
- **Source:** `exist` template questions
- **Rule:** If question matches "moving pedestrian|bicycle|motorcycle" AND answer is "yes" → 1
- **Also:** `status` template where answer is "moving" and object is pedestrian/bicycle/motorcycle

### `focus_object_type`
- **Source:** `object`, `exist`, `status` templates with ego-centric spatial references
- **Rule:** Collect object types mentioned in ego-centric questions (containing "of me"). Priority resolution: ped > cyc > car. Prefer objects in "front" direction.
- **Mapping:**
  - pedestrian → ped
  - bicycle, motorcycle, with rider, without rider → cyc
  - car, truck, bus, construction vehicle, trailer → car

### `focus_relation`
- **Source:** Spatial patterns in questions: "to the {front|back|front left|front right|back left|back right} of me"
- **Rule:** Extract relation for the focus object. "front left" and "front right" both map to "front". "back left" and "back right" both map to "back".

### `stop_required`
- **Source:** `status` template for objects in front of ego
- **Rule:** If any object directly in front has status "stopped" or "parked" → 1

### `speed_intent`
- **Source:** Composite of `stop_required` and `has_vru_risk`
- **Rule:**
  - stopped/parked object in front → slow_down
  - VRU risk in front → slow_down
  - Otherwise → unknown (conservative default)

### `yield_required`
- **Source:** Composite of `has_vru_risk` and `focus_relation`
- **Rule:** If VRU risk AND focus object is in front/crossing → 1

---

## Dropped Slots (v1.0)

| Slot | Reason | Future Plan |
|------|--------|-------------|
| `traffic_light` | 0% coverage in nuScenes-QA (no traffic light questions) | Add via nuScenes map API or separate annotation |
| `lane_intent` | 0% coverage (no lane-change questions in QA) | Derive from ego trajectory + HD map lane boundaries |

---

## Encoding for Model Input

For feeding into the model as conditional tokens:

```python
# Categorical slots → integer IDs
SLOT_VOCABS = {
    "stop_required":     {0: 0, 1: 1},
    "speed_intent":      {"keep": 0, "slow_down": 1, "accelerate": 2, "unknown": 3},
    "yield_required":    {0: 0, 1: 1},
    "focus_object_type": {"car": 0, "ped": 1, "cyc": 2, "none": 3},
    "focus_relation":    {"front": 0, "back": 1, "left": 2, "right": 3, "unknown": 4},
    "has_vru_risk":      {0: 0, 1: 1},
}
# Total semantic tokens: 6 (one per active slot)
# Each token is an integer index into a learned embedding table
```

---

## Quality Control Checklist

- [ ] Per-slot: sample 200 non-default instances, manually verify accuracy
- [ ] Report accuracy per slot (target: ≥ 80%)
- [ ] Check coverage per slot (threshold: ≥ 5%)
- [ ] Check inter-slot consistency (e.g., has_vru_risk=1 should correlate with focus_object_type ∈ {ped, cyc})
- [ ] Verify no train/test scene leakage

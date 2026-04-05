<div align="center">

# 🏔️ Alpamayo 1

### Bridging Reasoning and Action Prediction for Generalizable Autonomous Driving

[![HuggingFace](https://img.shields.io/badge/🤗%20Model-Alpamayo--R1--10B-blue)](https://huggingface.co/nvidia/Alpamayo-R1-10B)
[![arXiv](https://img.shields.io/badge/arXiv-2511.00088-b31b1b.svg)](https://arxiv.org/abs/2511.00088)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](./LICENSE)

</div>

_Note: Following the release of [NVIDIA Alpamayo](https://nvidianews.nvidia.com/news/alpamayo-autonomous-vehicle-development) at CES 2026, Alpamayo-R1 has been renamed to Alpamayo 1._

### 1. Install uv (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

### 2. Set up the environment

```bash
uv venv ar1_venv
source ar1_venv/bin/activate
uv sync --active
```

### 3. Authenticate with HuggingFace

The model requires access to gated resources. Request access here:
- 🤗 [Physical AI AV Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
- 🤗 [Alpamayo Model Weights](https://huggingface.co/nvidia/Alpamayo-R1-10B)

Then authenticate:

```bash
hf auth login
```

Get your token at: https://huggingface.co/settings/tokens

## Running Inference

### Test script

NOTE: This script will download both some example data (relatively small) and the model weights (22 GB).
The latter can be particularly slow depending on network bandwidth.
For reference, it takes around 2.5 minutes on a 100 MB/s wired connection.

```bash
python src/alpamayo_r1/test_inference.py
```

In case you would like to obtain more trajectories and reasoning traces, please feel free to change
the `num_traj_samples=1` argument to a higher number (Line 60).

### Interactive notebook

We provide a notebook with similar inference code at `notebook/inference.ipynb`.

## Project Structure

```
alpamayo/
├── notebook/
│   └── inference.ipynb                  # Example notebook
├── src/
│   └── alpamayo_r1/
│       ├── action_space/
│       │   └── ...                      # Action space definitions
│       ├── diffusion/
│       │   └── ...                      # Diffusion model components
│       ├── geometry/
│       │   └── ...                      # Geometry utilities and modules
│       ├── models/
│       │   ├── ...                      # Model components and utils functions
│       ├── __init__.py                  # Package marker
│       ├── config.py                    # Model and experiment configuration
│       ├── helper.py                    # Utility functions
│       ├── load_physical_aiavdataset.py # Dataset loader
│       ├── test_inference.py            # Inference test script
├── pyproject.toml                       # Project dependencies
└── uv.lock                              # Locked dependency versions
```

## Data Contract (Step A)

> This section defines the input/output contract for the entire experiment pipeline.
> See [`data_schema.json`](./data_schema.json) for the formal JSON Schema.

### Coordinate System

All trajectories use the **ego-centric local frame at t0** (`ego_t0`):

| Axis | Direction |
|------|-----------|
| **x** | Forward (longitudinal) |
| **y** | Left (lateral) |
| **z** | Up (vertical) |

The transform from world to local frame is:

```
xyz_local = R_t0⁻¹ @ (xyz_world - xyz_t0)
```

where `R_t0` and `xyz_t0` are the ego rotation and position at reference time t0.

### Temporal Convention

| Parameter | Value |
|-----------|-------|
| Frequency | 10 Hz |
| Time step (dt) | 0.1 s |
| History steps | 16 (1.6 s) |
| Future steps | **64 (6.4 s)** |
| History range | [t0 − 1.5s, t0] |
| Future range | [t0 + 0.1s, t0 + 6.4s] |

### Inputs

#### 1. Multi-Camera Images

4 cameras × 4 frames each, covering t0 − 0.3s to t0:

| Camera | Index | FOV |
|--------|-------|-----|
| `camera_cross_left_120fov` | 0 | 120° |
| `camera_front_wide_120fov` | 1 | 120° |
| `camera_cross_right_120fov` | 2 | 120° |
| `camera_front_tele_30fov` | 6 | 30° |

Shape: `(4, 4, 3, H, W)`, dtype: `uint8`, values in [0, 255].

#### 2. Ego History

| Field | Shape | Unit | Notes |
|-------|-------|------|-------|
| `ego_history_xyz` | `(1, 1, 16, 3)` | meters | Last step (index 15) is origin = (0,0,0) |
| `ego_history_rot` | `(1, 1, 16, 3, 3)` | SO(3) | Last step is identity matrix |

#### 3. Structured Semantic Slots (added in Step B)

Extracted from nuScenes-QA, keyed by `sample_token`. Three groups of slots:

**Rule slots:**
| Slot | Values | Default |
|------|--------|---------|
| `traffic_light` | red, yellow, green, unknown | unknown |
| `stop_required` | 0, 1 | 0 |
| `speed_intent` | keep, slow_down, accelerate, unknown | unknown |
| `yield_required` | 0, 1 | 0 |

**Interaction slots:**
| Slot | Values | Default |
|------|--------|---------|
| `focus_object_type` | car, ped, cyc, none | none |
| `focus_relation` | front, crossing, left, right, unknown | unknown |
| `has_vru_risk` | 0, 1 | 0 |

**Lane slots:**
| Slot | Values | Default |
|------|--------|---------|
| `lane_intent` | keep, left_change, right_change, unknown | unknown |

### Outputs (Control Sequence)

The model predicts an **action sequence** of shape `(64, 2)`:

| Channel | Meaning | Unit | Raw Range |
|---------|---------|------|-----------|
| dim 0 | Longitudinal acceleration | m/s² | [−9.8, 9.8] |
| dim 1 | Curvature (1/radius) | rad/m | [−0.2, 0.2] |

The trajectory `(64, 3)` in meters is reconstructed from (acceleration, curvature) via the **unicycle kinematic model** (see `UnicycleAccelCurvatureActionSpace.action_to_traj`).

### Alignment with nuScenes

- Each sample is identified by a **`sample_token`** from nuScenes.
- Train/val/test splits are done **by `scene_id`** (not by sample) to prevent data leakage.
- nuScenes-QA provides multiple QA pairs per `sample_token`; these are aggregated into the structured semantic slots defined above.

---

## Troubleshooting

### Flash Attention issues

The model uses Flash Attention 2 by default. If you encounter compatibility issues:

```python
# Use PyTorch's scaled dot-product attention instead
config.attn_implementation = "sdpa"
```

## License

Apache License 2.0 - see [LICENSE](./LICENSE) for details.

## Disclaimer

Alpamayo 1 is a pre-trained reasoning model designed to accelerate research and development in the autonomous vehicle (AV) domain. It is intended to serve as a foundation for a range of AV-related use cases-from instantiating an end-to-end backbone for autonomous driving to enabling reasoning-based auto-labeling tools. In short, it should be viewed as a building block for developing customized AV applications.

Important notes:

- Alpamayo 1 is provided solely for research, experimentation, and evaluation purposes.
- Alpamayo 1 is not a fully fledged driving stack. Among other limitations, it lacks access to critical real-world sensor inputs, does not incorporate required diverse and redundant safety mechanisms, and has not undergone automotive-grade validation for deployment.

By using this model, you acknowledge that it is a research tool intended to support scientific inquiry, benchmarking, and exploration—not a substitute for a certified AV stack. The developers and contributors disclaim any responsibility or liability for the use of the model or its outputs.

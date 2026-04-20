#!/usr/bin/env python3
"""
Step C.6 — Train Teacher Model with Semantic Conditioning
==========================================================
Builds on top of the baseline checkpoint from C.5 by adding:
  1. Structured semantic slots injected as text tokens into the prompt
  2. Optional safety/comfort constraint losses

The semantic slots are encoded as natural language tokens in the user message,
so the VLM's attention mechanism naturally routes semantic information to the
expert network — no architecture changes needed.

Requirements:
    pip install nuscenes-devkit torch transformers accelerate bitsandbytes peft tqdm

Usage (multi-GPU):
    accelerate launch --num_processes 8 step_c6_train_teacher.py \
        --model_path nvidia/Alpamayo-R1-10B \
        --baseline_checkpoint checkpoints/baseline/best \
        --nuscenes_root /path/to/nuscenes \
        --index_path nuscenes_sample_index.json \
        --semantic_jsonl data/structured/train.jsonl \
        --semantic_val_jsonl data/structured/val.jsonl \
        --output_dir checkpoints/teacher_v1
"""

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
#  Safety / Comfort Constraint Losses
# ═══════════════════════════════════════════════════════════════════════


def compute_constraint_losses(
    pred_actions: torch.Tensor,
    ego_history_xyz: torch.Tensor,
    ego_history_rot: torch.Tensor,
    action_space,
    dt: float = 0.1,
    ay_max: float = 3.0,
    jerk_max: float = 5.0,
    kappa_rate_max: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Compute differentiable safety and comfort constraint penalties.

    These are soft penalties (ReLU hinge loss) applied to derived quantities
    from the predicted actions.

    Args:
        pred_actions: (B, T, 2) predicted actions [accel, curvature] (normalized)
        ego_history_xyz: (B, T_hist, 3) history positions
        ego_history_rot: (B, T_hist, 3, 3) history rotations
        action_space: UnicycleAccelCurvatureActionSpace instance
        dt: time step
        ay_max: lateral acceleration threshold (m/s²)
        jerk_max: longitudinal jerk threshold (m/s³)
        kappa_rate_max: curvature rate threshold (rad/m/s)

    Returns:
        Dict of scalar loss tensors
    """
    # Denormalize actions to physical units
    accel = pred_actions[..., 0] * action_space.accel_std.to(pred_actions.device) + \
            action_space.accel_mean.to(pred_actions.device)
    kappa = pred_actions[..., 1] * action_space.curvature_std.to(pred_actions.device) + \
            action_space.curvature_mean.to(pred_actions.device)

    losses = {}

    # 1. Longitudinal jerk penalty: |d(accel)/dt| < jerk_max
    jerk = torch.diff(accel, dim=-1) / dt  # (B, T-1)
    losses["jerk"] = F.relu(jerk.abs() - jerk_max).mean()

    # 2. Curvature rate penalty: |d(kappa)/dt| < kappa_rate_max
    kappa_rate = torch.diff(kappa, dim=-1) / dt  # (B, T-1)
    losses["kappa_rate"] = F.relu(kappa_rate.abs() - kappa_rate_max).mean()

    # 3. Lateral acceleration penalty: |v * kappa| < ay_max (approximate)
    # Estimate velocity from history
    with torch.no_grad():
        t0_states = action_space.estimate_t0_states(ego_history_xyz, ego_history_rot)
        v0 = t0_states["v"]  # (B,)

    # Integrate velocity from acceleration
    velocity = torch.cat([
        v0.unsqueeze(-1),
        v0.unsqueeze(-1) + torch.cumsum(accel * dt, dim=-1),
    ], dim=-1)  # (B, T+1)
    v = velocity[:, :-1]  # (B, T)

    ay = v * kappa  # lateral acceleration ≈ v²κ (simplified as v*κ for small curvature)
    losses["lateral_accel"] = F.relu(ay.abs() - ay_max).mean()

    return losses


# ═══════════════════════════════════════════════════════════════════════
#  Training step with semantics and constraints
# ═══════════════════════════════════════════════════════════════════════


def _unwrap(model):
    """Unwrap DDP/FSDP wrapper to access original model attributes."""
    return model.module if hasattr(model, "module") else model


def _yaw_from_rotmat(rot: torch.Tensor) -> torch.Tensor:
    """Extract yaw from rotation matrix (..., 3, 3)."""
    return torch.atan2(rot[..., 1, 0], rot[..., 0, 0])


def _rotz_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    """Build Z-axis rotation matrix from yaw (...)."""
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    out_shape = yaw.shape + (3, 3)
    r = torch.zeros(out_shape, device=yaw.device, dtype=yaw.dtype)
    r[..., 0, 0] = c
    r[..., 0, 1] = -s
    r[..., 1, 0] = s
    r[..., 1, 1] = c
    r[..., 2, 2] = 1.0
    return r


def augment_trajectory_batch(
    ego_history_xyz: torch.Tensor,
    ego_history_rot: torch.Tensor,
    ego_future_xyz: torch.Tensor,
    ego_future_rot: torch.Tensor,
    aug_prob: float = 0.5,
    xy_noise_std: float = 0.03,
    yaw_noise_deg: float = 2.0,
    mirror_prob: float = 0.2,
):
    """Apply lightweight SE(2) augmentation in local ego frame.

    This augmentation only touches trajectory tensors (not images), so keep
    perturbations small to avoid vision-trajectory mismatch.
    """
    if aug_prob <= 0:
        return ego_history_xyz, ego_history_rot, ego_future_xyz, ego_future_rot

    B = ego_history_xyz.shape[0]
    device = ego_history_xyz.device
    dtype = ego_history_xyz.dtype

    hist_xyz = ego_history_xyz.clone()
    fut_xyz = ego_future_xyz.clone()
    hist_rot = ego_history_rot.clone()
    fut_rot = ego_future_rot.clone()

    apply_mask = (torch.rand(B, device=device) < aug_prob).to(dtype=dtype)
    apply_mask_xyz = apply_mask.view(B, 1, 1)
    apply_mask_rot = apply_mask

    # Random global translation jitter in local frame.
    if xy_noise_std > 0:
        delta_xy = torch.randn(B, 2, device=device, dtype=dtype) * xy_noise_std
        hist_xyz[:, 0, :, :2] = hist_xyz[:, 0, :, :2] + apply_mask_xyz * delta_xy.unsqueeze(1)
        fut_xyz[:, 0, :, :2] = fut_xyz[:, 0, :, :2] + apply_mask_xyz * delta_xy.unsqueeze(1)

    # Random yaw rotation.
    if yaw_noise_deg > 0:
        yaw_delta = (
            torch.randn(B, device=device, dtype=dtype)
            * (yaw_noise_deg * math.pi / 180.0)
        ) * apply_mask_rot
        cos_d = torch.cos(yaw_delta)
        sin_d = torch.sin(yaw_delta)
        rot2 = torch.stack(
            [torch.stack([cos_d, -sin_d], dim=-1), torch.stack([sin_d, cos_d], dim=-1)],
            dim=-2,
        )  # (B, 2, 2)
        hist_xy = hist_xyz[:, 0, :, :2]
        fut_xy = fut_xyz[:, 0, :, :2]
        hist_xyz[:, 0, :, :2] = torch.einsum("bij,btj->bti", rot2, hist_xy)
        fut_xyz[:, 0, :, :2] = torch.einsum("bij,btj->bti", rot2, fut_xy)

        hist_yaw = _yaw_from_rotmat(hist_rot[:, 0])
        fut_yaw = _yaw_from_rotmat(fut_rot[:, 0])
        hist_rot[:, 0] = _rotz_from_yaw(hist_yaw + yaw_delta.unsqueeze(1))
        fut_rot[:, 0] = _rotz_from_yaw(fut_yaw + yaw_delta.unsqueeze(1))

    # Left-right mirror in local frame (y -> -y, yaw -> -yaw).
    if mirror_prob > 0:
        mirror_mask = ((torch.rand(B, device=device) < mirror_prob) & (apply_mask > 0)).to(dtype)
        m_xyz = mirror_mask.view(B, 1, 1)
        hist_xyz[:, 0, :, 1] = hist_xyz[:, 0, :, 1] * (1 - 2 * m_xyz.squeeze(-1))
        fut_xyz[:, 0, :, 1] = fut_xyz[:, 0, :, 1] * (1 - 2 * m_xyz.squeeze(-1))

        hist_yaw = _yaw_from_rotmat(hist_rot[:, 0])
        fut_yaw = _yaw_from_rotmat(fut_rot[:, 0])
        hist_yaw = torch.where(mirror_mask.unsqueeze(1) > 0, -hist_yaw, hist_yaw)
        fut_yaw = torch.where(mirror_mask.unsqueeze(1) > 0, -fut_yaw, fut_yaw)
        hist_rot[:, 0] = _rotz_from_yaw(hist_yaw)
        fut_rot[:, 0] = _rotz_from_yaw(fut_yaw)

    return hist_xyz, hist_rot, fut_xyz, fut_rot


def build_longtail_weights(dataset, factor: float = 2.0):
    """Build per-sample weights for long-tail oversampling."""
    if factor <= 1.0:
        return None

    base_ds = dataset.dataset if isinstance(dataset, Subset) else dataset
    subset_idx = dataset.indices if isinstance(dataset, Subset) else None
    samples = base_ds.samples
    semantic_slots = getattr(base_ds, "semantic_slots", {})

    def _weight_for_token(token: str) -> float:
        w = 1.0
        slots = semantic_slots.get(token, {})
        rule = slots.get("rule", {})
        inter = slots.get("interaction", {})

        if int(rule.get("stop_required", 0)) == 1:
            w *= factor
        if int(rule.get("yield_required", 0)) == 1:
            w *= factor
        if int(inter.get("has_vru_risk", 0)) == 1:
            w *= factor

        focus_obj = str(inter.get("focus_object_type", "none"))
        if focus_obj in {"ped", "cyc"}:
            w *= factor

        focus_rel = str(inter.get("focus_relation", "none"))
        if focus_obj == "car" and focus_rel in {"front", "crossing"}:
            w *= factor

        speed_intent = str(rule.get("speed_intent", "unknown"))
        if speed_intent in {"slow_down", "accelerate"}:
            w *= factor

        return w

    if subset_idx is None:
        tokens = [s["sample_token"] for s in samples]
    else:
        tokens = [samples[i]["sample_token"] for i in subset_idx]
    weights = [_weight_for_token(t) for t in tokens]
    return torch.tensor(weights, dtype=torch.double)


def load_oracle_targets(npz_path: str) -> dict[str, torch.Tensor]:
    """Load oracle future trajectories from .npz file.

    Expected keys:
      - tokens: (N,) object/str sample tokens
      - oracle_xyz: (N, T, 3) float32 future trajectories in local frame
    """
    if not npz_path or not Path(npz_path).exists():
        return {}

    data = np.load(npz_path, allow_pickle=True)
    if "tokens" not in data or "oracle_xyz" not in data:
        raise ValueError(f"Oracle npz must contain 'tokens' and 'oracle_xyz': {npz_path}")

    tokens = data["tokens"]
    oracle_xyz = data["oracle_xyz"]
    if len(tokens) != len(oracle_xyz):
        raise ValueError("oracle targets length mismatch between tokens and oracle_xyz")

    out = {}
    for i in range(len(tokens)):
        token = str(tokens[i])
        out[token] = torch.tensor(oracle_xyz[i], dtype=torch.float32)
    return out


def attach_oracle_targets_to_batch(batch: dict, oracle_map: dict[str, torch.Tensor]):
    """Attach oracle future xyz to batch if available.

    Writes batch['oracle_future_xyz'] with shape (B,1,T,3) when any oracle exists.
    Missing tokens fall back to GT future xyz for that sample.
    """
    if not oracle_map:
        return

    tokens = batch.get("sample_token", [])
    if not tokens:
        return

    gt_future = batch["ego_future_xyz"]  # (B,1,T,3)
    rows = []
    hit = 0
    for i, tok in enumerate(tokens):
        key = str(tok)
        if key in oracle_map:
            rows.append(oracle_map[key].unsqueeze(0))  # (1,T,3)
            hit += 1
        else:
            rows.append(gt_future[i, 0].detach().cpu().unsqueeze(0))

    if hit == 0:
        return

    oracle_future_xyz = torch.stack(rows, dim=0)  # (B,1,T,3)
    batch["oracle_future_xyz"] = oracle_future_xyz
    batch["oracle_hit_count"] = hit


def load_sample_weight_map(json_path: str) -> dict[str, float]:
    """Load per-sample weights from external hard-mining json."""
    if not json_path or not Path(json_path).exists():
        return {}
    data = json.loads(Path(json_path).read_text())
    if "token_to_weight" in data:
        data = data["token_to_weight"]
    return {str(k): float(v) for k, v in data.items()}


def compute_hard_mining_weights_from_oracle(
    oracle_npz_path: str,
    base_weight: float = 1.0,
    min_weight: float = 1.0,
    max_weight: float = 6.0,
    exponent: float = 1.0,
) -> dict[str, float]:
    """Build token->weight map from oracle ADEs for Phase B hard mining."""
    if not oracle_npz_path or not Path(oracle_npz_path).exists():
        return {}

    data = np.load(oracle_npz_path, allow_pickle=True)
    if "tokens" not in data or "oracle_ade_full" not in data:
        raise ValueError(
            f"Hard-mining oracle npz must contain 'tokens' and 'oracle_ade_full': {oracle_npz_path}"
        )

    tokens = data["tokens"]
    ade = np.asarray(data["oracle_ade_full"], dtype=np.float32)
    if len(tokens) != len(ade):
        raise ValueError("Hard-mining oracle npz length mismatch between tokens and oracle_ade_full")

    q50 = float(np.quantile(ade, 0.5))
    q90 = float(np.quantile(ade, 0.9))
    denom = max(q90 - q50, 1e-6)

    weights = {}
    for token, err in zip(tokens, ade, strict=False):
        hard_score = max(float(err) - q50, 0.0) / denom
        weight = base_weight + hard_score ** exponent
        weight = min(max(weight, min_weight), max_weight)
        weights[str(token)] = float(weight)
    return weights


def merge_sample_weight_maps(*weight_maps: dict[str, float]) -> dict[str, float]:
    """Merge multiple token->weight maps multiplicatively."""
    merged: dict[str, float] = {}
    for weight_map in weight_maps:
        if not weight_map:
            continue
        for token, weight in weight_map.items():
            merged[token] = merged.get(token, 1.0) * float(weight)
    return merged


def build_external_sample_weights(dataset, weight_map: dict[str, float]):
    """Build sampler weights from external token->weight map."""
    if not weight_map:
        return None

    base_ds = dataset.dataset if isinstance(dataset, Subset) else dataset
    subset_idx = dataset.indices if isinstance(dataset, Subset) else None
    samples = base_ds.samples

    if subset_idx is None:
        tokens = [s["sample_token"] for s in samples]
    else:
        tokens = [samples[i]["sample_token"] for i in subset_idx]

    weights = [float(weight_map.get(str(t), 1.0)) for t in tokens]
    return torch.tensor(weights, dtype=torch.double)


def training_step_semantic(
    model,
    processor,
    batch: dict,
    device: torch.device,
    lambda_safety: float = 0.1,
    lambda_comfort: float = 0.1,
    use_constraints: bool = True,
    time_weights: torch.Tensor | None = None,
    jerk_threshold: float = 5.0,
    aug_prob: float = 0.0,
    aug_xy_noise_std: float = 0.0,
    aug_yaw_noise_deg: float = 0.0,
    aug_mirror_prob: float = 0.0,
    oracle_mix_alpha: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Training step with semantic conditioning and optional constraint losses."""
    import einops
    from step_c_nuscenes_dataset import (
        create_message_with_semantics,
        encode_semantic_slots_to_text,
    )

    raw = _unwrap(model)

    B = batch["ego_history_xyz"].shape[0]
    ego_history_xyz = batch["ego_history_xyz"].to(device)
    ego_history_rot = batch["ego_history_rot"].to(device)
    ego_future_xyz = batch["ego_future_xyz"].to(device)
    ego_future_rot = batch["ego_future_rot"].to(device)

    target_future_xyz = ego_future_xyz
    if oracle_mix_alpha > 0 and "oracle_future_xyz" in batch:
        oracle_xyz = batch["oracle_future_xyz"].to(device)
        a = float(max(0.0, min(1.0, oracle_mix_alpha)))
        target_future_xyz = a * oracle_xyz + (1.0 - a) * ego_future_xyz

    if aug_prob > 0:
        ego_history_xyz, ego_history_rot, ego_future_xyz, ego_future_rot = augment_trajectory_batch(
            ego_history_xyz=ego_history_xyz,
            ego_history_rot=ego_history_rot,
            ego_future_xyz=ego_future_xyz,
            ego_future_rot=ego_future_rot,
            aug_prob=aug_prob,
            xy_noise_std=aug_xy_noise_std,
            yaw_noise_deg=aug_yaw_noise_deg,
            mirror_prob=aug_mirror_prob,
        )

    # ── 1. Convert GT trajectory to actions ────────────────────────────
    with torch.no_grad():
        gt_actions = raw.action_space.traj_to_action(
            traj_history_xyz=ego_history_xyz[:, 0],
            traj_history_rot=ego_history_rot[:, 0],
            traj_future_xyz=target_future_xyz[:, 0],
            traj_future_rot=ego_future_rot[:, 0],
        )

    # ── 2. Build messages WITH semantic slots ──────────────────────────
    semantic_slots_list = batch.get("semantic_slots", [None] * B)

    all_input_ids = []
    all_pixel_values = []
    all_image_grid_thw = []

    for i in range(B):
        frames = batch["image_frames"][i]

        sem_text = None
        if semantic_slots_list[i] is not None:
            sem_text = encode_semantic_slots_to_text(semantic_slots_list[i])
        flat_frames = frames.flatten(0, 1)
        messages = create_message_with_semantics(flat_frames, sem_text)

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            return_dict=True,
            return_tensors="pt",
        )
        all_input_ids.append(inputs["input_ids"])
        if "pixel_values" in inputs:
            all_pixel_values.append(inputs["pixel_values"])
        if "image_grid_thw" in inputs:
            all_image_grid_thw.append(inputs["image_grid_thw"])

    # Pad input_ids
    max_len = max(ids.shape[1] for ids in all_input_ids)
    pad_id = raw.tokenizer.pad_token_id or 0
    padded_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros(B, max_len, dtype=torch.long)

    for i, ids in enumerate(all_input_ids):
        L = ids.shape[1]
        padded_ids[i, :L] = ids[0]
        attention_mask[i, :L] = 1

    padded_ids = padded_ids.to(device)
    attention_mask = attention_mask.to(device)

    # Fuse trajectory history tokens
    traj_data_vlm = {
        "ego_history_xyz": ego_history_xyz,
        "ego_history_rot": ego_history_rot,
    }
    padded_ids = raw.fuse_traj_tokens(padded_ids, traj_data_vlm)

    vlm_kwargs = {"attention_mask": attention_mask}
    if all_pixel_values:
        vlm_kwargs["pixel_values"] = torch.cat(all_pixel_values, dim=0).to(device)
    if all_image_grid_thw:
        vlm_kwargs["image_grid_thw"] = torch.cat(all_image_grid_thw, dim=0).to(device)

    # ── 3. VLM forward (frozen) ────────────────────────────────────────
    with torch.no_grad():
        vlm_out = raw.vlm(
            input_ids=padded_ids,
            use_cache=True,
            return_dict=True,
            **vlm_kwargs,
        )
        prompt_cache = vlm_out.past_key_values
        prefill_seq_len = prompt_cache.get_seq_length()

    # ── 4. Flow Matching ───────────────────────────────────────────────
    x1 = gt_actions.float()
    x0 = torch.randn_like(x1)
    t = torch.rand(B, 1, 1, device=device)
    x_t = (1 - t) * x0 + t * x1

    n_diffusion_tokens = raw.action_space.get_action_space_dims()[0]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        future_token_embeds = raw.action_in_proj(x_t, t)

        position_ids = torch.arange(n_diffusion_tokens, device=device)
        position_ids = einops.repeat(position_ids, "l -> 3 b l", b=B).clone()

        if hasattr(raw.vlm.model, "rope_deltas") and raw.vlm.model.rope_deltas is not None:
            rope_deltas = raw.vlm.model.rope_deltas
        else:
            rope_deltas = torch.zeros(B, 1, device=device, dtype=torch.long)

        offset = torch.full((B,), prefill_seq_len, device=device, dtype=torch.long)
        delta = rope_deltas + offset[:, None]
        position_ids += delta.to(position_ids.device)

        expert_attn_mask = torch.zeros(
            (B, 1, n_diffusion_tokens, prefill_seq_len + n_diffusion_tokens),
            dtype=torch.float32,
            device=device,
        )

        forward_kwargs = {}
        if raw.config.expert_non_causal_attention:
            forward_kwargs["is_causal"] = False

        expert_out = raw.expert(
            inputs_embeds=future_token_embeds,
            position_ids=position_ids,
            past_key_values=prompt_cache,
            attention_mask=expert_attn_mask,
            use_cache=True,
            **forward_kwargs,
        )

        prompt_cache.crop(prefill_seq_len)

        last_hidden = expert_out.last_hidden_state[:, -n_diffusion_tokens:]
        pred_v = raw.action_out_proj(last_hidden).view(B, *raw.action_space.get_action_space_dims())

    # ── 5. Losses (in float32) ─────────────────────────────────────────
    pred_v_f32 = pred_v.float()
    target_v = x1 - x0
    if time_weights is not None:
        # time_weights: (T,) or (T, 1), weight per waypoint
        w = time_weights.to(pred_v_f32.device)
        if w.ndim == 1:
            w = w.unsqueeze(-1)  # (T, 1)
        per_step_mse = ((pred_v_f32 - target_v) ** 2) * w.unsqueeze(0)  # (B, T, 2)
        loss_fm = per_step_mse.mean()
    else:
        loss_fm = F.mse_loss(pred_v_f32, target_v)

    loss_dict = {"flow_matching": loss_fm.item()}
    total_loss = loss_fm

    # Constraint losses (on the predicted vector field at t=1, which approximates the clean action)
    if use_constraints:
        # Use x_t at t≈1 as proxy for predicted clean actions
        pred_actions_approx = x_t + (1 - t) * pred_v  # approximate clean sample

        constraint_losses = compute_constraint_losses(
            pred_actions=pred_actions_approx.detach() + pred_v - pred_v.detach(),  # straight-through
            ego_history_xyz=ego_history_xyz[:, 0],
            ego_history_rot=ego_history_rot[:, 0],
            action_space=raw.action_space,
            jerk_max=jerk_threshold,
        )

        for name, c_loss in constraint_losses.items():
            loss_dict[f"constraint_{name}"] = c_loss.item()

        loss_safety = constraint_losses.get("lateral_accel", torch.tensor(0.0))
        loss_comfort = constraint_losses.get("jerk", torch.tensor(0.0)) + \
                       constraint_losses.get("kappa_rate", torch.tensor(0.0))

        total_loss = loss_fm + lambda_safety * loss_safety + lambda_comfort * loss_comfort
        loss_dict["total"] = total_loss.item()

    return total_loss, loss_dict


# ═══════════════════════════════════════════════════════════════════════
#  Load model with baseline checkpoint
# ═══════════════════════════════════════════════════════════════════════


def load_model_from_baseline(
    model_path: str,
    baseline_checkpoint: str | None,
    lora_rank: int = 32,
    lora_alpha: int = 64,
):
    """Load model and optionally restore from baseline checkpoint.

    If baseline_checkpoint is provided, loads LoRA weights and action projections.
    The loaded LoRA uses the checkpoint's own rank config (ignoring lora_rank arg).
    If no checkpoint, creates fresh LoRA with the specified rank.
    """
    from step_c5_train_baseline import setup_model_for_training

    if baseline_checkpoint and Path(baseline_checkpoint).exists():
        lora_path = os.path.join(baseline_checkpoint, "expert_lora")
        has_lora_ckpt = Path(lora_path).exists()
    else:
        has_lora_ckpt = False

    # When loading from checkpoint, use a minimal rank for initial setup
    # (it will be replaced by the checkpoint's LoRA anyway)
    init_rank = 8 if has_lora_ckpt else lora_rank
    init_alpha = 16 if has_lora_ckpt else lora_alpha
    model, processor = setup_model_for_training(model_path, init_rank, init_alpha)

    if baseline_checkpoint and Path(baseline_checkpoint).exists():
        logger.info(f"Loading baseline checkpoint from {baseline_checkpoint}")

        if has_lora_ckpt:
            from peft import PeftModel
            model.expert = PeftModel.from_pretrained(
                model.expert.base_model.model,
                lora_path,
                is_trainable=True,
            )
            logger.info("  Loaded LoRA adapter for expert (rank from checkpoint)")

        in_proj_path = os.path.join(baseline_checkpoint, "action_in_proj.pt")
        if Path(in_proj_path).exists():
            model.action_in_proj.load_state_dict(
                torch.load(in_proj_path, map_location="cpu", weights_only=True)
            )
            logger.info("  Loaded action_in_proj weights")

        out_proj_path = os.path.join(baseline_checkpoint, "action_out_proj.pt")
        if Path(out_proj_path).exists():
            model.action_out_proj.load_state_dict(
                torch.load(out_proj_path, map_location="cpu", weights_only=True)
            )
            logger.info("  Loaded action_out_proj weights")

    return model, processor


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="Train teacher with semantic conditioning")
    parser.add_argument("--model_path", type=str, default="nvidia/Alpamayo-R1-10B",
                        help="HuggingFace repo name OR local directory path")
    parser.add_argument("--processor_path", type=str, default=None,
                        help="Local path to Qwen3-VL-2B-Instruct (image processor)")
    parser.add_argument("--vlm_path", type=str, default=None,
                        help="Local path to Qwen3-VL-8B-Instruct (VLM tokenizer/config)")
    parser.add_argument("--baseline_checkpoint", type=str, default=None,
                        help="Path to baseline checkpoint from step_c5 (optional)")
    parser.add_argument("--nuscenes_root", type=str, required=True)
    parser.add_argument("--index_path", type=str, required=True)
    parser.add_argument("--semantic_jsonl", type=str, required=True,
                        help="train.jsonl from step_b2")
    parser.add_argument("--semantic_val_jsonl", type=str, default=None,
                        help="val.jsonl from step_b2")
    parser.add_argument("--output_dir", type=str, default="checkpoints/teacher_v1")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr_proj", type=float, default=5e-5)
    parser.add_argument("--lr_lora", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=300)
    parser.add_argument("--lambda_safety", type=float, default=0.1)
    parser.add_argument("--lambda_comfort", type=float, default=0.1)
    parser.add_argument("--use_constraints", action="store_true", default=True)
    parser.add_argument("--no_constraints", action="store_true")
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--time_weight_near", type=float, default=1.0,
                        help="Loss weight for near waypoints (0-1s). >1 to emphasize")
    parser.add_argument("--time_weight_far", type=float, default=1.0,
                        help="Loss weight for far waypoints (3-6.4s). <1 to de-emphasize")
    parser.add_argument("--jerk_threshold", type=float, default=5.0,
                        help="Jerk threshold for constraint loss (m/s³)")
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stopping patience (0=disabled)")
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--aug_prob", type=float, default=0.0,
                        help="Probability to apply trajectory augmentation per sample")
    parser.add_argument("--aug_xy_noise_std", type=float, default=0.0,
                        help="Std of XY translation jitter in meters")
    parser.add_argument("--aug_yaw_noise_deg", type=float, default=0.0,
                        help="Std of random yaw perturbation in degrees")
    parser.add_argument("--aug_mirror_prob", type=float, default=0.0,
                        help="Probability of left-right mirror augmentation")
    parser.add_argument("--longtail_oversample_factor", type=float, default=1.0,
                        help=">1 enables long-tail oversampling via weighted sampler")
    parser.add_argument("--oracle_targets_npz", type=str, default=None,
                        help="Path to oracle targets npz (tokens + oracle_xyz) for Phase A distillation")
    parser.add_argument("--oracle_mix_alpha", type=float, default=0.0,
                        help="Mix ratio for oracle target: target = a*oracle + (1-a)*gt")
    parser.add_argument("--sample_weight_json", type=str, default=None,
                        help="Path to token->weight json for weighted sampling")
    parser.add_argument("--phaseb_oracle_npz", type=str, default=None,
                        help="Oracle target npz with oracle_ade_full for Phase B hard mining")
    parser.add_argument("--phaseb_hard_weight_base", type=float, default=1.0,
                        help="Base additive weight used by Phase B hard mining")
    parser.add_argument("--phaseb_hard_weight_max", type=float, default=6.0,
                        help="Maximum per-sample hard-mining weight")
    parser.add_argument("--phaseb_hard_weight_exp", type=float, default=1.0,
                        help="Exponent for Phase B hard-mining score shaping")
    parser.add_argument("--num_frames", type=int, default=4,
                        help="Camera frames per camera (2=current+past, 4=default)")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=500)
    parser.add_argument("--val_every_steps", type=int, default=500)
    parser.add_argument("--save_every_epoch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=10)
    args = parser.parse_args()

    if args.no_constraints:
        args.use_constraints = False

    os.makedirs(args.output_dir, exist_ok=True)

    # Enable offline mode for local model paths
    if Path(args.model_path).is_dir():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.processor_path:
        os.environ["ALPAMAYO_PROCESSOR_PATH"] = args.processor_path
    if args.vlm_path:
        os.environ["ALPAMAYO_VLM_PATH"] = args.vlm_path

    with open(os.path.join(args.output_dir, "train_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # ── Accelerate setup ───────────────────────────────────────────────
    try:
        from accelerate import Accelerator
        accelerator = Accelerator(
            gradient_accumulation_steps=args.grad_accum,
            mixed_precision="bf16",
        )
        device = accelerator.device
        is_main = accelerator.is_main_process
        use_accelerate = True
    except ImportError:
        device = torch.device("cuda")
        is_main = True
        use_accelerate = False

    # ── Load datasets with semantics ───────────────────────────────────
    from step_c_nuscenes_dataset import NuScenesAlpamayoDataset, collate_fn

    train_dataset = NuScenesAlpamayoDataset(
        nuscenes_root=args.nuscenes_root,
        index_path=args.index_path,
        split="train",
        semantic_jsonl=args.semantic_jsonl,
        num_frames=args.num_frames,
    )

    val_jsonl = args.semantic_val_jsonl or args.semantic_jsonl.replace("train", "val")
    val_dataset = NuScenesAlpamayoDataset(
        nuscenes_root=args.nuscenes_root,
        index_path=args.index_path,
        split="val",
        semantic_jsonl=val_jsonl,
        num_frames=args.num_frames,
    )

    if args.max_train_samples and args.max_train_samples < len(train_dataset):
        train_dataset = Subset(train_dataset, list(range(args.max_train_samples)))
    if args.max_val_samples and args.max_val_samples < len(val_dataset):
        val_dataset = Subset(val_dataset, list(range(args.max_val_samples)))

    oracle_map = {}
    if args.oracle_targets_npz:
        oracle_map = load_oracle_targets(args.oracle_targets_npz)
        if is_main:
            logger.info(f"Loaded oracle targets: {len(oracle_map)} from {args.oracle_targets_npz}")

    sample_weight_map = {}
    if args.sample_weight_json:
        sample_weight_map = load_sample_weight_map(args.sample_weight_json)
        if is_main:
            logger.info(f"Loaded sample weights: {len(sample_weight_map)} from {args.sample_weight_json}")

    phaseb_hard_weight_map = {}
    if args.phaseb_oracle_npz:
        phaseb_hard_weight_map = compute_hard_mining_weights_from_oracle(
            args.phaseb_oracle_npz,
            base_weight=args.phaseb_hard_weight_base,
            min_weight=1.0,
            max_weight=args.phaseb_hard_weight_max,
            exponent=args.phaseb_hard_weight_exp,
        )
        if is_main:
            logger.info(
                "Loaded Phase B hard-mining weights: "
                f"{len(phaseb_hard_weight_map)} from {args.phaseb_oracle_npz}"
            )

    merged_weight_map = merge_sample_weight_maps(sample_weight_map, phaseb_hard_weight_map)

    train_sampler = None
    sampler_weights = None
    if merged_weight_map:
        sampler_weights = build_external_sample_weights(train_dataset, merged_weight_map)
        if sampler_weights is not None and is_main:
            logger.info("Using merged hard-mining sample weights")
    elif args.longtail_oversample_factor > 1.0:
        sampler_weights = build_longtail_weights(train_dataset, factor=args.longtail_oversample_factor)
        if sampler_weights is not None and is_main:
            logger.info(
                f"Using long-tail oversampling factor={args.longtail_oversample_factor:.2f}"
            )

    if sampler_weights is not None:
        train_sampler = WeightedRandomSampler(
            weights=sampler_weights,
            num_samples=len(sampler_weights),
            replacement=True,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=2, collate_fn=collate_fn,
    )

    # ── Load model from baseline ───────────────────────────────────────
    model, processor = load_model_from_baseline(
        args.model_path, args.baseline_checkpoint,
        args.lora_rank, args.lora_alpha,
    )
    model.to(device)

    # ── Optimizer ──────────────────────────────────────────────────────
    lora_params = []
    proj_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora" in name.lower():
            lora_params.append(param)
        else:
            proj_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": proj_params, "lr": args.lr_proj},
            {"params": lora_params, "lr": args.lr_lora},
        ],
        weight_decay=args.weight_decay,
    )

    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = min(args.warmup_steps, total_steps // 5)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if use_accelerate:
        model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
            model, optimizer, train_loader, val_loader, scheduler
        )

    # ── Build time weights ──────────────────────────────────────────────
    time_weights = None
    if args.time_weight_near != 1.0 or args.time_weight_far != 1.0:
        n_waypoints = 64  # 6.4s at 10Hz
        tw = torch.ones(n_waypoints)
        tw[:10] = args.time_weight_near      # 0-1s
        tw[30:] = args.time_weight_far        # 3-6.4s
        tw = tw / tw.mean()  # normalize so total weight ≈ 1
        time_weights = tw
        if is_main:
            logger.info(f"Time weights: near={args.time_weight_near}, far={args.time_weight_far}")

    best_val_loss = float("inf")
    patience_counter = 0

    # ── Training loop ──────────────────────────────────────────────────
    if is_main:
        logger.info(f"Starting teacher training: {args.epochs} epochs")
        logger.info(f"Constraints: {'enabled' if args.use_constraints else 'disabled'}")
        logger.info(f"Lambda safety={args.lambda_safety}, comfort={args.lambda_comfort}")
        if args.aug_prob > 0:
            logger.info(
                "Augmentation enabled: "
                f"prob={args.aug_prob}, xy_std={args.aug_xy_noise_std}, "
                f"yaw_std_deg={args.aug_yaw_noise_deg}, mirror_prob={args.aug_mirror_prob}"
            )
        if args.patience > 0:
            logger.info(f"Early stopping patience: {args.patience}")
        if oracle_map and args.oracle_mix_alpha > 0:
            logger.info(
                f"Oracle distillation enabled: alpha={args.oracle_mix_alpha:.2f}, "
                f"oracle_samples={len(oracle_map)}"
            )
        if merged_weight_map:
            weights_arr = np.asarray(list(merged_weight_map.values()), dtype=np.float32)
            logger.info(
                "Phase B weighted sampling enabled: "
                f"count={len(weights_arr)}, mean={weights_arr.mean():.3f}, "
                f"p90={np.quantile(weights_arr, 0.9):.3f}, max={weights_arr.max():.3f}"
            )

    train_history = []

    for epoch in range(args.epochs):
        model.train()
        epoch_losses = []

        for batch_idx, batch in enumerate(train_loader):
            if use_accelerate:
                with accelerator.accumulate(model):
                    try:
                        if oracle_map:
                            attach_oracle_targets_to_batch(batch, oracle_map)
                        loss, loss_dict = training_step_semantic(
                            model, processor, batch, device,
                            lambda_safety=args.lambda_safety,
                            lambda_comfort=args.lambda_comfort,
                            use_constraints=args.use_constraints,
                            time_weights=time_weights,
                            jerk_threshold=args.jerk_threshold,
                            aug_prob=args.aug_prob,
                            aug_xy_noise_std=args.aug_xy_noise_std,
                            aug_yaw_noise_deg=args.aug_yaw_noise_deg,
                            aug_mirror_prob=args.aug_mirror_prob,
                            oracle_mix_alpha=args.oracle_mix_alpha,
                        )
                    except Exception as e:
                        logger.warning(f"Error at epoch {epoch} batch {batch_idx}: {e}")
                        loss = torch.tensor(0.0, device=device, requires_grad=True)
                        loss_dict = None

                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                if loss_dict is not None:
                    epoch_losses.append(loss_dict)
            else:
                try:
                    if oracle_map:
                        attach_oracle_targets_to_batch(batch, oracle_map)
                    loss, loss_dict = training_step_semantic(
                        model, processor, batch, device,
                        lambda_safety=args.lambda_safety,
                        lambda_comfort=args.lambda_comfort,
                        use_constraints=args.use_constraints,
                        time_weights=time_weights,
                        jerk_threshold=args.jerk_threshold,
                        aug_prob=args.aug_prob,
                        aug_xy_noise_std=args.aug_xy_noise_std,
                        aug_yaw_noise_deg=args.aug_yaw_noise_deg,
                        aug_mirror_prob=args.aug_mirror_prob,
                        oracle_mix_alpha=args.oracle_mix_alpha,
                    )
                except Exception as e:
                    logger.warning(f"Error at epoch {epoch} batch {batch_idx}: {e}")
                    optimizer.zero_grad()
                    continue

                loss = loss / args.grad_accum
                loss.backward()
                if (batch_idx + 1) % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                epoch_losses.append(loss_dict)

            if is_main and batch_idx % args.log_every == 0 and epoch_losses:
                loss_str = " ".join(f"{k}={v:.5f}" for k, v in epoch_losses[-1].items())
                logger.info(
                    f"Epoch {epoch+1}/{args.epochs} "
                    f"Step {batch_idx}/{len(train_loader)} "
                    f"{loss_str}"
                )

        # Epoch summary (gather losses across ranks for consistent state)
        if epoch_losses:
            avg_losses = {}
            for key in epoch_losses[0]:
                local_avg = np.mean([d[key] for d in epoch_losses if key in d])
                if use_accelerate:
                    t = torch.tensor([local_avg], device=device)
                    t = accelerator.reduce(t, reduction="mean")
                    avg_losses[key] = t.item()
                else:
                    avg_losses[key] = local_avg
            train_history.append({"epoch": epoch + 1, **avg_losses})

            if is_main:
                loss_str = " ".join(f"{k}={v:.5f}" for k, v in avg_losses.items())
                logger.info(f"Epoch {epoch+1} done. {loss_str}")

        # Early stopping check (DDP-safe: only rank 0 decides, then broadcast)
        should_stop = False
        if epoch_losses and is_main:
            current_loss = avg_losses.get("flow_matching", avg_losses.get("total", float("inf")))
            if current_loss < best_val_loss:
                best_val_loss = current_loss
                patience_counter = 0
                best_path = os.path.join(args.output_dir, "best")
                _save_checkpoint(model, best_path, use_accelerate,
                                 accelerator if use_accelerate else None)
                logger.info(f"  New best loss: {current_loss:.6f}")
            else:
                patience_counter += 1
                logger.info(f"  No improvement ({patience_counter}/{args.patience})")

            if args.patience > 0 and patience_counter >= args.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                should_stop = True

        if use_accelerate:
            stop_tensor = torch.tensor([1.0 if should_stop else 0.0], device=device)
            stop_tensor = accelerator.reduce(stop_tensor, reduction="max")
            should_stop = stop_tensor.item() > 0.5
        if should_stop:
            break

        # Save checkpoint (barrier ensures all ranks are synchronized)
        if use_accelerate:
            accelerator.wait_for_everyone()
        if is_main and (epoch + 1) % args.save_every_epoch == 0:
            save_path = os.path.join(args.output_dir, f"epoch_{epoch+1}")
            _save_checkpoint(model, save_path, use_accelerate,
                             accelerator if use_accelerate else None)

    # ── Final ──────────────────────────────────────────────────────────
    if is_main:
        save_path = os.path.join(args.output_dir, "final")
        _save_checkpoint(model, save_path, use_accelerate,
                         accelerator if use_accelerate else None)

        with open(os.path.join(args.output_dir, "training_history.json"), "w") as f:
            json.dump({"history": train_history, "config": vars(args)}, f, indent=2)

        logger.info(f"Teacher training complete. Checkpoints: {args.output_dir}")


def _save_checkpoint(model, path, use_accelerate, accelerator=None):
    """Save model checkpoint."""
    os.makedirs(path, exist_ok=True)
    unwrapped = accelerator.unwrap_model(model) if (use_accelerate and accelerator) else model

    if hasattr(unwrapped.expert, "save_pretrained"):
        unwrapped.expert.save_pretrained(os.path.join(path, "expert_lora"))

    torch.save(unwrapped.action_in_proj.state_dict(), os.path.join(path, "action_in_proj.pt"))
    torch.save(unwrapped.action_out_proj.state_dict(), os.path.join(path, "action_out_proj.pt"))
    logger.info(f"Checkpoint saved to {path}")


if __name__ == "__main__":
    main()

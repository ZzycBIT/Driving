#!/usr/bin/env python3
"""
Step C.5 — Train Baseline (Pure Trajectory, No Semantics)
==========================================================
Fine-tunes Alpamayo-R1's trajectory head on nuScenes using:
  - VLM: 4-bit NF4 quantized, completely frozen
  - Expert: bf16 with LoRA (rank=32)
  - action_in_proj + action_out_proj: full training

Training uses Flow Matching loss on the action space (acceleration, curvature).

Requirements:
    pip install nuscenes-devkit torch transformers accelerate bitsandbytes peft tqdm

Usage (single GPU):
    python step_c5_train_baseline.py \
        --model_path nvidia/Alpamayo-R1-10B \
        --nuscenes_root /path/to/nuscenes \
        --index_path nuscenes_sample_index.json \
        --output_dir checkpoints/baseline

Usage (multi-GPU with accelerate):
    accelerate launch --num_processes 8 step_c5_train_baseline.py \
        --model_path nvidia/Alpamayo-R1-10B \
        --nuscenes_root /path/to/nuscenes \
        --index_path nuscenes_sample_index.json \
        --output_dir checkpoints/baseline
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

# Add paths
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
#  Flow Matching Training Loss
# ═══════════════════════════════════════════════════════════════════════


def flow_matching_loss(
    pred_v: torch.Tensor,
    x1: torch.Tensor,
    x0: torch.Tensor,
) -> torch.Tensor:
    """Compute Flow Matching loss.

    The target vector field for conditional optimal transport is: v = x1 - x0
    Loss: MSE(pred_v, x1 - x0)

    Args:
        pred_v: (B, T, C) predicted vector field from expert
        x1: (B, T, C) ground truth actions
        x0: (B, T, C) sampled noise

    Returns:
        Scalar loss
    """
    target_v = x1 - x0
    return F.mse_loss(pred_v, target_v)


# ═══════════════════════════════════════════════════════════════════════
#  Training step: VLM forward + Expert flow matching
# ═══════════════════════════════════════════════════════════════════════


def _unwrap(model):
    """Unwrap DDP/FSDP wrapper to access original model attributes."""
    return model.module if hasattr(model, "module") else model


def training_step(
    model,
    processor,
    batch: dict,
    device: torch.device,
    create_message_fn,
) -> torch.Tensor:
    """Execute one training step.

    1. Run VLM forward (frozen) to get KV cache
    2. Convert GT trajectory to actions
    3. Sample noise and timesteps
    4. Run expert with noisy actions → predicted vector field
    5. Compute Flow Matching loss

    Args:
        model: AlpamayoR1 model (may be DDP-wrapped)
        processor: Qwen VL processor
        batch: collated batch from dataloader
        device: torch device
        create_message_fn: function to create chat messages from frames

    Returns:
        Scalar loss tensor
    """
    import einops
    from alpamayo_r1.models.token_utils import to_special_token

    raw = _unwrap(model)

    B = batch["ego_history_xyz"].shape[0]
    ego_history_xyz = batch["ego_history_xyz"].to(device)  # (B, 1, 16, 3)
    ego_history_rot = batch["ego_history_rot"].to(device)  # (B, 1, 16, 3, 3)
    ego_future_xyz = batch["ego_future_xyz"].to(device)  # (B, 1, 64, 3)
    ego_future_rot = batch["ego_future_rot"].to(device)  # (B, 1, 64, 3, 3)

    # ── 1. Convert GT trajectory to actions ────────────────────────────
    with torch.no_grad():
        gt_actions = raw.action_space.traj_to_action(
            traj_history_xyz=ego_history_xyz[:, 0],
            traj_history_rot=ego_history_rot[:, 0],
            traj_future_xyz=ego_future_xyz[:, 0],
            traj_future_rot=ego_future_rot[:, 0],
        )  # (B, 64, 2) — normalized

    # ── 2. VLM forward to get KV cache (frozen, no grad) ──────────────
    # Process each sample's images separately (may have different sizes)
    all_input_ids = []
    all_pixel_values = []
    all_image_grid_thw = []

    for i in range(B):
        frames = batch["image_frames"][i]  # (4, num_frames, 3, H, W)
        flat_frames = frames.flatten(0, 1)  # (N, 3, H, W)
        messages = create_message_fn(flat_frames)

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

    # Pad input_ids to same length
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

    # Prepare pixel values
    vlm_kwargs = {"attention_mask": attention_mask}
    if all_pixel_values:
        vlm_kwargs["pixel_values"] = torch.cat(all_pixel_values, dim=0).to(device)
    if all_image_grid_thw:
        vlm_kwargs["image_grid_thw"] = torch.cat(all_image_grid_thw, dim=0).to(device)

    # VLM forward (teacher forcing up to the prompt, no generation)
    with torch.no_grad():
        vlm_out = raw.vlm(
            input_ids=padded_ids,
            use_cache=True,
            return_dict=True,
            **vlm_kwargs,
        )
        prompt_cache = vlm_out.past_key_values
        prefill_seq_len = prompt_cache.get_seq_length()

    # ── 3. Flow Matching: sample noise and timestep ────────────────────
    x1 = gt_actions.float()
    x0 = torch.randn_like(x1)
    t = torch.rand(B, 1, 1, device=device)
    x_t = (1 - t) * x0 + t * x1

    # ── 4. Expert forward: predict vector field ────────────────────────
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

    # ── 5. Compute loss in float32 for numerical stability ─────────────
    loss = flow_matching_loss(pred_v.float(), x1, x0)

    return loss


# ═══════════════════════════════════════════════════════════════════════
#  Model setup with QLoRA
# ═══════════════════════════════════════════════════════════════════════


def setup_model_for_training(model_path: str, lora_rank: int = 32, lora_alpha: int = 64):
    """Load model with 4-bit VLM and LoRA on expert.

    Returns:
        model: AlpamayoR1 with quantized VLM and LoRA expert
        processor: Qwen VL processor
        trainable_params: list of (name, param) that require grad
    """
    from transformers import BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    logger.info("Loading model with 4-bit quantization...")

    # Load the full model first, then quantize VLM
    from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
    from alpamayo_r1 import helper

    # BitsAndBytes config — skip modules that need full-precision training
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=[
            "action_in_proj", "action_out_proj",
            "action_space", "diffusion",
        ],
    )

    model = AlpamayoR1.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        quantization_config=bnb_config,
    )

    # ── Freeze VLM completely ──────────────────────────────────────────
    for param in model.vlm.parameters():
        param.requires_grad = False

    # ── Freeze trajectory tokenizers (only if they are nn.Module) ──────
    if model.traj_tokenizer is not None and hasattr(model.traj_tokenizer, "parameters"):
        for param in model.traj_tokenizer.parameters():
            param.requires_grad = False
    if model.hist_traj_tokenizer is not None and hasattr(model.hist_traj_tokenizer, "parameters"):
        for param in model.hist_traj_tokenizer.parameters():
            param.requires_grad = False

    # ── Apply LoRA to expert ───────────────────────────────────────────
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model.expert = get_peft_model(model.expert, lora_config)
    logger.info("LoRA applied to expert:")
    model.expert.print_trainable_parameters()

    # ── Ensure action projections are trainable (kept in bf16) ─────────
    for param in model.action_in_proj.parameters():
        param.requires_grad = True
    for param in model.action_out_proj.parameters():
        param.requires_grad = True

    # ── Freeze action_space (non-trainable) ────────────────────────────
    if hasattr(model.action_space, "parameters"):
        for param in model.action_space.parameters():
            param.requires_grad = False

    # ── Freeze diffusion (only used for inference sampling) ────────────
    if hasattr(model.diffusion, "parameters"):
        for param in model.diffusion.parameters():
            param.requires_grad = False

    # Summary
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total params: {total:,}")
    logger.info(f"Trainable params: {trainable:,} ({trainable/total*100:.2f}%)")

    processor = helper.get_processor(model.tokenizer)

    return model, processor


# ═══════════════════════════════════════════════════════════════════════
#  Validation loop
# ═══════════════════════════════════════════════════════════════════════


@torch.no_grad()
def validate(
    model,
    processor,
    val_loader: DataLoader,
    device: torch.device,
    create_message_fn,
    max_batches: int | None = None,
) -> dict:
    """Run validation and compute metrics."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for i, batch in enumerate(val_loader):
        if max_batches and i >= max_batches:
            break
        try:
            loss = training_step(model, processor, batch, device, create_message_fn)
            total_loss += loss.item()
            n_batches += 1
        except Exception as e:
            logger.warning(f"Validation error on batch {i}: {e}")
            continue

    model.train()

    if n_batches == 0:
        return {"val_loss": float("inf")}

    return {"val_loss": total_loss / n_batches}


# ═══════════════════════════════════════════════════════════════════════
#  Main training loop
# ═══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="Train baseline trajectory model")
    parser.add_argument("--model_path", type=str, default="nvidia/Alpamayo-R1-10B",
                        help="HuggingFace repo name OR local directory path")
    parser.add_argument("--processor_path", type=str, default=None,
                        help="Local path to Qwen3-VL-2B-Instruct (image processor)")
    parser.add_argument("--vlm_path", type=str, default=None,
                        help="Local path to Qwen3-VL-8B-Instruct (VLM tokenizer/config)")
    parser.add_argument("--nuscenes_root", type=str, required=True)
    parser.add_argument("--index_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="checkpoints/baseline")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=1, help="Per-GPU batch size")
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr_proj", type=float, default=1e-4, help="LR for action projections")
    parser.add_argument("--lr_lora", type=float, default=2e-5, help="LR for LoRA params")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=500)
    parser.add_argument("--val_every_steps", type=int, default=500)
    parser.add_argument("--save_every_epoch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=10)
    args = parser.parse_args()

    # ── Setup ──────────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)

    # Enable offline mode for local model paths
    if Path(args.model_path).is_dir():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.processor_path:
        os.environ["ALPAMAYO_PROCESSOR_PATH"] = args.processor_path
    if args.vlm_path:
        os.environ["ALPAMAYO_VLM_PATH"] = args.vlm_path

    # Save config
    with open(os.path.join(args.output_dir, "train_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Detect device (works with both single GPU and accelerate)
    try:
        from accelerate import Accelerator
        accelerator = Accelerator(
            gradient_accumulation_steps=args.grad_accum,
            mixed_precision="bf16",
        )
        device = accelerator.device
        is_main = accelerator.is_main_process
        use_accelerate = True
        logger.info(f"Using accelerate with {accelerator.num_processes} processes")
    except ImportError:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_main = True
        use_accelerate = False
        logger.info(f"Using single device: {device}")

    # ── Load datasets ──────────────────────────────────────────────────
    from step_c_nuscenes_dataset import NuScenesAlpamayoDataset, collate_fn

    if is_main:
        logger.info("Loading datasets...")

    train_dataset = NuScenesAlpamayoDataset(
        nuscenes_root=args.nuscenes_root,
        index_path=args.index_path,
        split="train",
    )
    val_dataset = NuScenesAlpamayoDataset(
        nuscenes_root=args.nuscenes_root,
        index_path=args.index_path,
        split="val",
    )

    if args.max_train_samples and args.max_train_samples < len(train_dataset):
        train_dataset = Subset(train_dataset, list(range(args.max_train_samples)))
    if args.max_val_samples and args.max_val_samples < len(val_dataset):
        val_dataset = Subset(val_dataset, list(range(args.max_val_samples)))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
    )

    # ── Load model ─────────────────────────────────────────────────────
    model, processor = setup_model_for_training(
        args.model_path,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    model.to(device)

    from alpamayo_r1 import helper
    create_message_fn = helper.create_message

    # ── Optimizer with param groups ────────────────────────────────────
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

    # Cosine scheduler with warmup
    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = min(args.warmup_steps, total_steps // 5)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ── Accelerate preparation ─────────────────────────────────────────
    if use_accelerate:
        model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
            model, optimizer, train_loader, val_loader, scheduler
        )

    # ── Training loop ──────────────────────────────────────────────────
    if is_main:
        logger.info(f"Starting training: {args.epochs} epochs, {len(train_loader)} batches/epoch")
        logger.info(f"Effective batch size: {args.batch_size * args.grad_accum * (accelerator.num_processes if use_accelerate else 1)}")

    global_step = 0
    best_val_loss = float("inf")
    train_losses = []

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            try:
                if use_accelerate:
                    with accelerator.accumulate(model):
                        loss = training_step(model, processor, batch, device, create_message_fn)
                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                else:
                    loss = training_step(model, processor, batch, device, create_message_fn)
                    loss = loss / args.grad_accum
                    loss.backward()
                    if (batch_idx + 1) % args.grad_accum == 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], 1.0
                        )
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                        global_step += 1

                epoch_loss += loss.item()
                epoch_batches += 1

                # Logging
                if is_main and batch_idx % args.log_every == 0:
                    lr = optimizer.param_groups[0]["lr"]
                    logger.info(
                        f"Epoch {epoch+1}/{args.epochs} "
                        f"Step {batch_idx}/{len(train_loader)} "
                        f"Loss: {loss.item():.6f} LR: {lr:.2e}"
                    )

            except Exception as e:
                import traceback
                logger.warning(f"Training error at epoch {epoch} batch {batch_idx}: {e}")
                if batch_idx < 3:
                    traceback.print_exc()
                optimizer.zero_grad()
                continue

            # Periodic validation
            if use_accelerate:
                cur_step = batch_idx
            else:
                cur_step = global_step

            if args.val_every_steps > 0 and cur_step > 0 and cur_step % args.val_every_steps == 0:
                if is_main:
                    val_metrics = validate(
                        model, processor, val_loader, device, create_message_fn,
                        max_batches=50,
                    )
                    logger.info(f"  Validation: loss={val_metrics['val_loss']:.6f}")

                    if val_metrics["val_loss"] < best_val_loss:
                        best_val_loss = val_metrics["val_loss"]
                        save_path = os.path.join(args.output_dir, "best")
                        _save_checkpoint(model, save_path, use_accelerate, accelerator if use_accelerate else None)
                        logger.info(f"  New best model saved to {save_path}")

        # Epoch summary
        avg_loss = epoch_loss / max(epoch_batches, 1)
        train_losses.append(avg_loss)

        if is_main:
            logger.info(f"Epoch {epoch+1} complete. Avg loss: {avg_loss:.6f}")

            # Save checkpoint
            if (epoch + 1) % args.save_every_epoch == 0:
                save_path = os.path.join(args.output_dir, f"epoch_{epoch+1}")
                _save_checkpoint(model, save_path, use_accelerate, accelerator if use_accelerate else None)

            # Full validation
            val_metrics = validate(
                model, processor, val_loader, device, create_message_fn,
                max_batches=100,
            )
            logger.info(f"  Full validation: loss={val_metrics['val_loss']:.6f}")

            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                save_path = os.path.join(args.output_dir, "best")
                _save_checkpoint(model, save_path, use_accelerate, accelerator if use_accelerate else None)
                logger.info(f"  New best model saved")

    # ── Final save ─────────────────────────────────────────────────────
    if is_main:
        save_path = os.path.join(args.output_dir, "final")
        _save_checkpoint(model, save_path, use_accelerate, accelerator if use_accelerate else None)

        # Save training history
        history = {
            "train_losses": train_losses,
            "best_val_loss": best_val_loss,
            "config": vars(args),
        }
        with open(os.path.join(args.output_dir, "training_history.json"), "w") as f:
            json.dump(history, f, indent=2)

        logger.info(f"Training complete. Best val loss: {best_val_loss:.6f}")
        logger.info(f"Checkpoints saved to: {args.output_dir}")


def _save_checkpoint(model, path, use_accelerate, accelerator=None):
    """Save model checkpoint (LoRA weights + action projections)."""
    os.makedirs(path, exist_ok=True)

    if use_accelerate and accelerator is not None:
        unwrapped = accelerator.unwrap_model(model)
    else:
        unwrapped = model

    # Save LoRA adapter
    if hasattr(unwrapped.expert, "save_pretrained"):
        unwrapped.expert.save_pretrained(os.path.join(path, "expert_lora"))

    # Save action projections (full weights)
    torch.save(
        unwrapped.action_in_proj.state_dict(),
        os.path.join(path, "action_in_proj.pt"),
    )
    torch.save(
        unwrapped.action_out_proj.state_dict(),
        os.path.join(path, "action_out_proj.pt"),
    )

    logger.info(f"Checkpoint saved to {path}")


if __name__ == "__main__":
    main()

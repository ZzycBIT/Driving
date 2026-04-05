#!/usr/bin/env python3
"""
Step D.7 — Full evaluation with long-tail scenario subsets.
============================================================
Evaluates models on the full val set AND scenario-specific subsets
identified from semantic slots (VRU risk, yield, stop, interactions).

Usage:
    python step_d_eval_subsets.py \
        --model_path /path/to/Alpamayo-R1-10B \
        --processor_path /path/to/Qwen3-VL-2B-Instruct \
        --vlm_path /path/to/Qwen3-VL-8B-Instruct \
        --checkpoint outputs/teacher/best \
        --nuscenes_root /path/to/nuscenes \
        --index_path scripts/nuscenes_sample_index.json \
        --semantic_jsonl scripts/data/structured/val.jsonl \
        --output eval_teacher_subsets.json \
        --tag "Teacher" \
        --gpu 0
"""

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from step_c_nuscenes_dataset import NuScenesAlpamayoDataset
from step_c_eval_metrics import compute_all_metrics, format_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_semantic_index(jsonl_path: str) -> dict[str, dict]:
    """Load semantic slots indexed by sample_token."""
    index = {}
    with open(jsonl_path) as f:
        for line in f:
            rec = json.loads(line)
            index[rec["sample_token"]] = rec.get("semantic_slots", {})
    logger.info(f"Loaded semantic slots for {len(index)} samples")
    return index


def classify_scenario(slots: dict) -> list[str]:
    """Assign scenario tags to a sample based on its semantic slots."""
    tags = ["all"]
    rule = slots.get("rule", {})
    inter = slots.get("interaction", {})

    if inter.get("has_vru_risk", 0) == 1:
        tags.append("vru_risk")
    if rule.get("yield_required", 0) == 1:
        tags.append("yield")
    if rule.get("stop_required", 0) == 1:
        tags.append("stop")
    if inter.get("focus_object_type") in ("ped", "cyc"):
        tags.append("ped_cyc_interaction")
    if inter.get("focus_object_type") == "car" and inter.get("focus_relation") in ("front", "crossing"):
        tags.append("car_conflict")
    if rule.get("speed_intent") in ("slow_down", "accelerate"):
        tags.append("speed_change")

    if len(tags) == 1:
        tags.append("normal")

    return tags


def load_model(args):
    """Load model with optional fine-tuned checkpoint (same as step_c_eval_finetuned)."""
    if Path(args.model_path).is_dir():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.processor_path:
        os.environ["ALPAMAYO_PROCESSOR_PATH"] = args.processor_path
    if args.vlm_path:
        os.environ["ALPAMAYO_VLM_PATH"] = args.vlm_path

    from transformers import BitsAndBytesConfig
    from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
    from alpamayo_r1 import helper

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
        args.model_path,
        dtype=torch.bfloat16,
        quantization_config=bnb_config,
        device_map={"": args.gpu},
    )
    logger.info("Base model loaded with 4-bit quantization")

    if args.checkpoint:
        ckpt = Path(args.checkpoint)
        logger.info(f"Loading checkpoint from {ckpt}")

        lora_path = ckpt / "expert_lora"
        if lora_path.exists():
            from peft import PeftModel
            model.expert = PeftModel.from_pretrained(
                model.expert, str(lora_path), is_trainable=False
            )
            logger.info("  LoRA adapter loaded")

        in_proj = ckpt / "action_in_proj.pt"
        if in_proj.exists():
            model.action_in_proj.load_state_dict(
                torch.load(str(in_proj), map_location=f"cuda:{args.gpu}", weights_only=True)
            )
        out_proj = ckpt / "action_out_proj.pt"
        if out_proj.exists():
            model.action_out_proj.load_state_dict(
                torch.load(str(out_proj), map_location=f"cuda:{args.gpu}", weights_only=True)
            )
        logger.info("  Checkpoint loaded")

    model.eval()
    processor = helper.get_processor(model.tokenizer)
    return model, processor


MAX_TRAJ_PER_BATCH = 3  # max that fits in 24GB with 4-bit model


def _run_inference_single(model, processor, sample, device, num_traj_samples=3,
                          semantic_text=None, diffusion_steps=None):
    """Run one batch of inference (must fit in GPU memory)."""
    from alpamayo_r1 import helper

    image_frames = sample["image_frames"]
    if isinstance(image_frames, list):
        image_frames = image_frames[0]
    flat_frames = image_frames.flatten(0, 1)
    if semantic_text is not None:
        from step_c_nuscenes_dataset import create_message_with_semantics
        messages = create_message_with_semantics(flat_frames, semantic_text)
    else:
        messages = helper.create_message(flat_frames)
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False,
        continue_final_message=True, return_dict=True, return_tensors="pt",
    )

    ego_history_xyz = sample["ego_history_xyz"]
    ego_history_rot = sample["ego_history_rot"]
    if ego_history_xyz.ndim == 3:
        ego_history_xyz = ego_history_xyz.unsqueeze(0)
        ego_history_rot = ego_history_rot.unsqueeze(0)

    model_inputs = {
        "tokenized_data": inputs,
        "ego_history_xyz": ego_history_xyz,
        "ego_history_rot": ego_history_rot,
    }
    model_inputs = helper.to_device(model_inputs, device)

    diffusion_kwargs = {}
    if diffusion_steps is not None:
        diffusion_kwargs["inference_step"] = diffusion_steps

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=model_inputs, top_p=0.98, temperature=0.6,
            num_traj_samples=num_traj_samples, max_generation_length=256,
            return_extra=True,
            diffusion_kwargs=diffusion_kwargs if diffusion_kwargs else None,
        )

    return pred_xyz.cpu(), pred_rot.cpu()


def run_inference(model, processor, sample, device, num_traj_samples=3,
                  semantic_text=None, diffusion_steps=None):
    """Run inference, automatically splitting into batches if needed for VRAM."""
    if num_traj_samples <= MAX_TRAJ_PER_BATCH:
        result = _run_inference_single(model, processor, sample, device,
                                       num_traj_samples, semantic_text, diffusion_steps)
        torch.cuda.empty_cache()
        return result

    all_xyz, all_rot = [], []
    remaining = num_traj_samples
    while remaining > 0:
        batch_n = min(remaining, MAX_TRAJ_PER_BATCH)
        xyz, rot = _run_inference_single(model, processor, sample, device,
                                         batch_n, semantic_text, diffusion_steps)
        all_xyz.append(xyz)
        all_rot.append(rot)
        remaining -= batch_n
        del xyz, rot
        torch.cuda.empty_cache()
        import gc; gc.collect()

    return torch.cat(all_xyz, dim=2), torch.cat(all_rot, dim=2)


def main():
    parser = argparse.ArgumentParser(description="Step D.7 — Eval with scenario subsets")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--processor_path", type=str, default=None)
    parser.add_argument("--vlm_path", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--nuscenes_root", type=str, required=True)
    parser.add_argument("--index_path", type=str, required=True)
    parser.add_argument("--semantic_jsonl", type=str, required=True,
                        help="val.jsonl with semantic slots for scenario classification")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--output", type=str, default="eval_subsets.json")
    parser.add_argument("--tag", type=str, default="Model")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_traj_samples", type=int, default=3)
    parser.add_argument("--diffusion_steps", type=int, default=None,
                        help="Override diffusion inference steps (default: model default=10)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--inject_semantics", action="store_true",
                        help="Inject semantic slot text into model prompt during inference")
    parser.add_argument("--original_semantic_jsonl", type=str, default=None,
                        help="Original (un-noised) val.jsonl for consistent scenario classification")
    parser.add_argument("--save_npz", type=str, default=None,
                        help="Save raw predictions to .npz for multi-round merging")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = f"cuda:{args.gpu}"

    # ── 1. Load data ──────────────────────────────────────────────────
    logger.info("Loading dataset...")
    dataset = NuScenesAlpamayoDataset(
        nuscenes_root=args.nuscenes_root,
        index_path=args.index_path,
        split=args.split,
    )
    sem_index = load_semantic_index(args.semantic_jsonl)

    n_samples = len(dataset)
    if args.max_samples and args.max_samples < n_samples:
        n_samples = args.max_samples
    logger.info(f"Evaluating {n_samples} samples")

    # ── 2. Load model ─────────────────────────────────────────────────
    model, processor = load_model(args)

    # ── 3. Run inference and classify ─────────────────────────────────
    if args.inject_semantics:
        from step_c_nuscenes_dataset import encode_semantic_slots_to_text
        logger.info("Semantic text injection ENABLED for inference")

    subset_preds = defaultdict(list)
    subset_gts = defaultdict(list)
    all_preds_list = []  # per-sample preds for npz
    all_gts_list = []
    all_tokens_list = []
    all_tags_list = []
    errors = 0

    # Load original (un-noised) slots for consistent scenario classification
    original_sem_path = args.original_semantic_jsonl
    if original_sem_path:
        original_sem_index = load_semantic_index(original_sem_path)
        logger.info(f"Using original semantic slots for classification from {original_sem_path}")
    else:
        original_sem_index = None

    start_time = time.time()
    for i in tqdm(range(n_samples), desc=f"Eval [{args.tag}]"):
        try:
            sample = dataset[i]
            token = sample["sample_token"]

            sem_text = None
            if args.inject_semantics:
                slots_for_prompt = sem_index.get(token, {})
                if slots_for_prompt:
                    sem_text = encode_semantic_slots_to_text(slots_for_prompt)

            pred_xyz, _ = run_inference(model, processor, sample, device,
                                        args.num_traj_samples, semantic_text=sem_text,
                                        diffusion_steps=args.diffusion_steps)
            pred = pred_xyz[0, 0].numpy()
            gt = sample["ego_future_xyz"][0, 0].numpy()
            del pred_xyz

            classify_index = original_sem_index if original_sem_index else sem_index
            slots = classify_index.get(token, {})
            tags = classify_scenario(slots)

            for tag in tags:
                subset_preds[tag].append(pred)
                subset_gts[tag].append(gt)

            all_preds_list.append(pred)
            all_gts_list.append(gt)
            all_tokens_list.append(token)
            all_tags_list.append(tags)

            del sample

        except Exception as e:
            if i < 3:
                import traceback
                traceback.print_exc()
            logger.warning(f"Error on sample {i}: {e}")
            errors += 1

    elapsed = time.time() - start_time
    logger.info(f"Done: {n_samples - errors} ok, {errors} errors, {elapsed:.1f}s")

    # ── 3b. Save raw predictions for multi-round merging ──────────────
    if args.save_npz and all_preds_list:
        np.savez(
            args.save_npz,
            preds=np.stack(all_preds_list),
            gts=np.stack(all_gts_list),
            tokens=np.array(all_tokens_list, dtype=object),
            tags_list=np.array(all_tags_list, dtype=object),
        )
        logger.info(f"Saved raw predictions to {args.save_npz}")

    # ── 4. Compute metrics per subset ─────────────────────────────────
    results = {}
    for subset_name in sorted(subset_preds.keys()):
        preds = np.stack(subset_preds[subset_name])
        gts = np.stack(subset_gts[subset_name])
        metrics = compute_all_metrics(preds, gts)
        metrics["count"] = len(preds)
        results[subset_name] = metrics

        report = format_report(metrics, f"{args.tag} — {subset_name} (n={len(preds)})")
        print(report)

    # ── 5. Save ───────────────────────────────────────────────────────
    with open(args.output, "w") as f:
        json.dump({
            "tag": args.tag,
            "checkpoint": args.checkpoint,
            "split": args.split,
            "total_samples": n_samples,
            "errors": errors,
            "inference_time_s": elapsed,
            "subsets": results,
        }, f, indent=2)
    logger.info(f"Saved to {args.output}")

    # ── 6. Summary table ──────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"  SUMMARY: {args.tag}")
    print(f"{'='*80}")
    print(f"{'Subset':<22} {'N':>5} {'ADE_1s':>8} {'ADE_3s':>8} {'ADE_full':>9} {'FDE_3s':>8} {'jerk':>8}")
    print(f"{'-'*22} {'-'*5} {'-'*8} {'-'*8} {'-'*9} {'-'*8} {'-'*8}")
    for name in sorted(results.keys()):
        m = results[name]
        print(f"{name:<22} {m['count']:>5} "
              f"{m.get('minADE_1s', float('nan')):>8.3f} "
              f"{m.get('minADE_3s', float('nan')):>8.3f} "
              f"{m.get('minADE_full', float('nan')):>9.3f} "
              f"{m.get('minFDE_3s', float('nan')):>8.3f} "
              f"{m.get('jerk_longitudinal_rms', float('nan')):>8.3f}")
    print()


if __name__ == "__main__":
    main()

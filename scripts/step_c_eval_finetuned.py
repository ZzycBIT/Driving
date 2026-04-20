#!/usr/bin/env python3
"""
Unified evaluation for zero-shot, baseline, and teacher models.
================================================================
Loads Alpamayo-R1 with optional LoRA + action projection checkpoints,
runs inference on nuScenes val, and reports ADE/FDE metrics.

Usage:
    # Zero-shot (no checkpoint)
    python step_c_eval_finetuned.py \
        --model_path /path/to/Alpamayo-R1-10B \
        --processor_path /path/to/Qwen3-VL-2B-Instruct \
        --vlm_path /path/to/Qwen3-VL-8B-Instruct \
        --nuscenes_root /path/to/nuscenes \
        --index_path nuscenes_sample_index.json \
        --output zero_shot_report.json \
        --tag "Zero-shot"

    # Baseline (with checkpoint)
    python step_c_eval_finetuned.py \
        --model_path /path/to/Alpamayo-R1-10B \
        --checkpoint outputs/baseline/best \
        ...
        --tag "Baseline"

    # Teacher (with checkpoint)
    python step_c_eval_finetuned.py \
        --model_path /path/to/Alpamayo-R1-10B \
        --checkpoint outputs/teacher/best \
        ...
        --tag "Teacher"
"""

import argparse
import json
import logging
import os
import sys
import time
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


def load_model(args):
    """Load model with optional fine-tuned checkpoint."""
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
        logger.info(f"Loading fine-tuned checkpoint from {ckpt}")

        lora_path = ckpt / "expert_lora"
        if lora_path.exists():
            from peft import PeftModel
            model.expert = PeftModel.from_pretrained(
                model.expert, str(lora_path), is_trainable=False
            )
            logger.info("  LoRA adapter loaded for expert")

        in_proj_path = ckpt / "action_in_proj.pt"
        if in_proj_path.exists():
            model.action_in_proj.load_state_dict(
                torch.load(str(in_proj_path), map_location=f"cuda:{args.gpu}", weights_only=True)
            )
            logger.info("  action_in_proj loaded")

        out_proj_path = ckpt / "action_out_proj.pt"
        if out_proj_path.exists():
            model.action_out_proj.load_state_dict(
                torch.load(str(out_proj_path), map_location=f"cuda:{args.gpu}", weights_only=True)
            )
            logger.info("  action_out_proj loaded")

    model.eval()
    processor = helper.get_processor(model.tokenizer)
    return model, processor


def run_inference(model, processor, sample, device, num_traj_samples=3):
    """Run model inference on a single sample."""
    from alpamayo_r1 import helper

    image_frames = sample["image_frames"]
    if isinstance(image_frames, list):
        image_frames = image_frames[0]
    flat_frames = image_frames.flatten(0, 1)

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

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=model_inputs, top_p=0.98, temperature=0.6,
            num_traj_samples=num_traj_samples, max_generation_length=256,
            return_extra=True,
        )

    return {
        "pred_xyz": pred_xyz.cpu(),
        "pred_rot": pred_rot.cpu(),
        "cot": extra.get("cot"),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Alpamayo-R1 (zero-shot or fine-tuned)")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--processor_path", type=str, default=None)
    parser.add_argument("--vlm_path", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to fine-tuned checkpoint dir (contains expert_lora/, action_*.pt)")
    parser.add_argument("--nuscenes_root", type=str, required=True)
    parser.add_argument("--index_path", type=str, required=True)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--time_step", type=float, default=0.1,
                        help="Dataset time step in seconds (default: 0.1 for 10Hz)")
    parser.add_argument("--num_frames", type=int, default=4,
                        help="Camera frames per camera (default: 4)")
    parser.add_argument("--num_history_steps", type=int, default=16,
                        help="History steps (default: 16)")
    parser.add_argument("--num_future_steps", type=int, default=64,
                        help="Future steps (default: 64)")
    parser.add_argument("--output", type=str, default="eval_report.json")
    parser.add_argument("--tag", type=str, default="Model",
                        help="Name tag for report header")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--start_index", type=int, default=0,
                        help="Start dataset index for debugging / partial eval")
    parser.add_argument("--num_traj_samples", type=int, default=3)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = f"cuda:{args.gpu}"

    logger.info("Loading dataset...")
    dataset = NuScenesAlpamayoDataset(
        nuscenes_root=args.nuscenes_root,
        index_path=args.index_path,
        split=args.split,
        time_step=args.time_step,
        num_frames=args.num_frames,
        num_history_steps=args.num_history_steps,
        num_future_steps=args.num_future_steps,
    )
    if args.start_index > 0:
        dataset = Subset(dataset, list(range(args.start_index, len(dataset))))
        logger.info(f"Skipping first {args.start_index} samples")
    if args.max_samples and args.max_samples < len(dataset):
        dataset = Subset(dataset, list(range(args.max_samples)))
        logger.info(f"Using {args.max_samples} samples")

    model, processor = load_model(args)

    all_pred_xyz, all_gt_xyz, all_tokens = [], [], []
    errors = 0

    logger.info(f"Running inference on {len(dataset)} samples...")
    start_time = time.time()

    for i in tqdm(range(len(dataset)), desc=f"Eval [{args.tag}]"):
        try:
            sample = dataset[i]
            result = run_inference(model, processor, sample, device, args.num_traj_samples)
            pred = result["pred_xyz"][0, 0].numpy()
            gt = sample["ego_future_xyz"][0, 0].numpy()
            all_pred_xyz.append(pred)
            all_gt_xyz.append(gt)
            all_tokens.append(sample["sample_token"])
        except Exception as e:
            logger.warning(f"Error on sample {i}: token={getattr(sample, 'get', lambda *_: 'unknown')('sample_token') if 'sample' in locals() else 'unloaded'} err={e}")
            if i < 3 or args.start_index > 0:
                import traceback
                traceback.print_exc()
            errors += 1

    elapsed = time.time() - start_time
    logger.info(f"Done: {len(all_pred_xyz)} ok, {errors} errors, {elapsed:.1f}s")

    if not all_pred_xyz:
        logger.error("No predictions. Exiting.")
        return

    pred_xyz = np.stack(all_pred_xyz)
    gt_xyz = np.stack(all_gt_xyz)

    metrics = compute_all_metrics(pred_xyz, gt_xyz)
    metrics["num_samples"] = len(all_pred_xyz)
    metrics["num_errors"] = errors
    metrics["inference_time_s"] = elapsed

    report = format_report(metrics, f"{args.tag} ({args.split})")
    print(report)

    with open(args.output, "w") as f:
        json.dump({
            "tag": args.tag,
            "checkpoint": args.checkpoint,
            "split": args.split,
            "metrics": metrics,
        }, f, indent=2)
    logger.info(f"Saved to {args.output}")


if __name__ == "__main__":
    main()

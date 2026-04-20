#!/usr/bin/env python3
"""
Step C.5 — Zero-shot Evaluation on nuScenes (Baseline Reference)
==================================================================
Runs the pretrained Alpamayo-R1 model on nuScenes val set WITHOUT any
fine-tuning, to establish a baseline reference number.

Requirements:
    pip install nuscenes-devkit torch transformers accelerate bitsandbytes

Usage:
    python step_c5_eval_baseline.py \
        --model_path /path/to/Alpamayo-R1-10B \
        --processor_path /path/to/Qwen3-VL-2B-Instruct \
        --vlm_path /path/to/Qwen3-VL-8B-Instruct \
        --nuscenes_root /path/to/nuscenes \
        --index_path nuscenes_sample_index.json \
        --split val \
        --output baseline_eval_report.json \
        --max_samples 200 \
        --num_traj_samples 3

Output:
    baseline_eval_report.json — full evaluation metrics
    baseline_predictions.pt  — raw predictions for later comparison
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# Add parent dir to path for imports
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from step_c_nuscenes_dataset import NuScenesAlpamayoDataset, collate_fn
from step_c_eval_metrics import compute_all_metrics, format_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_inference_on_sample(
    model,
    processor,
    sample: dict,
    device: str = "cuda",
    num_traj_samples: int = 3,
    max_gen_length: int = 256,
) -> dict:
    """Run model inference on a single nuScenes sample.

    Returns dict with pred_xyz, pred_rot, and optionally CoC text.
    """
    from alpamayo_r1 import helper

    # Prepare images: flatten (4, num_frames, 3, H, W) → (N, 3, H, W)
    image_frames = sample["image_frames"]
    if isinstance(image_frames, list):
        image_frames = image_frames[0]
    flat_frames = image_frames.flatten(0, 1)  # (N_cam * num_frames, 3, H, W)

    messages = helper.create_message(flat_frames)

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        continue_final_message=True,
        return_dict=True,
        return_tensors="pt",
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
            data=model_inputs,
            top_p=0.98,
            temperature=0.6,
            num_traj_samples=num_traj_samples,
            max_generation_length=max_gen_length,
            return_extra=True,
        )

    return {
        "pred_xyz": pred_xyz.cpu(),  # (1, num_sets, num_samples, T, 3)
        "pred_rot": pred_rot.cpu(),
        "cot": extra.get("cot"),
    }


def main():
    parser = argparse.ArgumentParser(description="Zero-shot evaluation on nuScenes")
    parser.add_argument("--model_path", type=str, default="nvidia/Alpamayo-R1-10B",
                        help="HuggingFace repo name OR local directory path")
    parser.add_argument("--processor_path", type=str, default=None,
                        help="Local path to Qwen3-VL-2B-Instruct (image processor)")
    parser.add_argument("--vlm_path", type=str, default=None,
                        help="Local path to Qwen3-VL-8B-Instruct (VLM tokenizer/config)")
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
    parser.add_argument("--output", type=str, default="baseline_eval_report.json")
    parser.add_argument("--save_predictions", type=str, default="baseline_predictions.pt")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit samples for quick testing")
    parser.add_argument("--num_traj_samples", type=int, default=3,
                        help="Trajectory samples per input (more = better minADE but slower)")
    parser.add_argument("--no_quantize", action="store_true",
                        help="Disable 4-bit quantization (requires more VRAM)")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU index for inference")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # ── 1. Load dataset ────────────────────────────────────────────────
    logger.info("Loading nuScenes dataset...")
    dataset = NuScenesAlpamayoDataset(
        nuscenes_root=args.nuscenes_root,
        index_path=args.index_path,
        split=args.split,
        time_step=args.time_step,
        num_frames=args.num_frames,
        num_history_steps=args.num_history_steps,
        num_future_steps=args.num_future_steps,
    )

    if args.max_samples and args.max_samples < len(dataset):
        indices = list(range(args.max_samples))
        dataset = Subset(dataset, indices)
        logger.info(f"Using {args.max_samples} samples for evaluation")

    # ── 2. Load model ──────────────────────────────────────────────────
    logger.info(f"Loading model from {args.model_path}...")

    import os
    if Path(args.model_path).is_dir():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.processor_path:
        os.environ["ALPAMAYO_PROCESSOR_PATH"] = args.processor_path
    if args.vlm_path:
        os.environ["ALPAMAYO_VLM_PATH"] = args.vlm_path

    from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
    from alpamayo_r1 import helper

    device = f"cuda:{args.gpu}"

    if args.no_quantize:
        model = AlpamayoR1.from_pretrained(
            args.model_path, dtype=torch.bfloat16
        ).to(device)
    else:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AlpamayoR1.from_pretrained(
            args.model_path,
            dtype=torch.bfloat16,
            quantization_config=bnb_config,
            device_map={"": args.gpu},
        )
        logger.info("Model loaded with 4-bit NF4 quantization")

    model.eval()
    processor = helper.get_processor(model.tokenizer)
    logger.info("Model loaded.")

    # ── 3. Run inference ───────────────────────────────────────────────
    all_pred_xyz = []
    all_gt_xyz = []
    all_tokens = []
    errors = 0

    logger.info(f"Running inference on {len(dataset)} samples...")
    start_time = time.time()

    for i in tqdm(range(len(dataset)), desc="Evaluating"):
        try:
            sample = dataset[i]
            result = run_inference_on_sample(
                model, processor, sample,
                device=device,
                num_traj_samples=args.num_traj_samples,
            )

            # pred_xyz: (1, num_sets, num_samples, T, 3) → (num_samples, T, 3)
            pred = result["pred_xyz"][0, 0].numpy()  # (num_samples, T, 3)
            gt = sample["ego_future_xyz"][0, 0].numpy()  # (T, 3)

            all_pred_xyz.append(pred)
            all_gt_xyz.append(gt)
            all_tokens.append(sample["sample_token"])

        except Exception as e:
            logger.warning(f"Error on sample {i}: {e}")
            errors += 1
            continue

    elapsed = time.time() - start_time
    logger.info(f"Inference done: {len(all_pred_xyz)} samples in {elapsed:.1f}s ({errors} errors)")

    if not all_pred_xyz:
        logger.error("No successful predictions. Exiting.")
        return

    # ── 4. Compute metrics ─────────────────────────────────────────────
    pred_xyz = np.stack(all_pred_xyz)  # (N, S, T, 3)
    gt_xyz = np.stack(all_gt_xyz)  # (N, T, 3)

    metrics = compute_all_metrics(pred_xyz, gt_xyz)
    metrics["num_samples"] = len(all_pred_xyz)
    metrics["num_errors"] = errors
    metrics["inference_time_s"] = elapsed
    metrics["seconds_per_sample"] = elapsed / max(len(all_pred_xyz), 1)

    # ── 5. Report ──────────────────────────────────────────────────────
    report = format_report(metrics, f"Alpamayo-R1 zero-shot ({args.split})")
    print(report)

    with open(args.output, "w") as f:
        json.dump({
            "model": args.model_path,
            "split": args.split,
            "num_traj_samples": args.num_traj_samples,
            "metrics": metrics,
        }, f, indent=2)
    logger.info(f"Report saved to {args.output}")

    # Save raw predictions for later comparison
    if args.save_predictions:
        torch.save({
            "pred_xyz": torch.from_numpy(pred_xyz),
            "gt_xyz": torch.from_numpy(gt_xyz),
            "sample_tokens": all_tokens,
        }, args.save_predictions)
        logger.info(f"Predictions saved to {args.save_predictions}")


if __name__ == "__main__":
    main()

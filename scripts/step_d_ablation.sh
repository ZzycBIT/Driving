#!/bin/bash
# Step D.8 — Ablation experiments
# Run from: cd /home/zyc/data-mnt/alpamayo
#
# This trains 3 ablation models + runs noise evaluation.
# Each takes ~8h on 8x 4090, total ~24h (can parallelize 2 at a time).

MODEL_PATH="/home/zyc/data-mnt/Alpamayo-R1-10B"
PROC_PATH="/home/zyc/data-mnt/models/Qwen3-VL-2B-Instruct"
VLM_PATH="/home/zyc/data-mnt/models/Qwen3-VL-8B-Instruct"
NS_ROOT="/home/zyc/data-mnt/datasets/nuscenes/"
INDEX="scripts/nuscenes_sample_index.json"
SEM_TRAIN="scripts/data/structured/train.jsonl"
SEM_VAL="scripts/data/structured/val.jsonl"
BASELINE_CKPT="outputs/baseline/best"

COMMON_ARGS="--model_path $MODEL_PATH \
    --processor_path $PROC_PATH \
    --vlm_path $VLM_PATH \
    --baseline_checkpoint $BASELINE_CKPT \
    --nuscenes_root $NS_ROOT \
    --index_path $INDEX \
    --semantic_jsonl $SEM_TRAIN \
    --semantic_val_jsonl $SEM_VAL \
    --epochs 10 --batch_size 2 --grad_accum 4 \
    --lr_proj 5e-5 --lr_lora 1e-5 --val_every_steps 500"

echo "============================================"
echo "  Ablation 1: No constraint losses"
echo "============================================"
accelerate launch --num_processes 8 scripts/step_c6_train_teacher.py \
    $COMMON_ARGS \
    --no_constraints \
    --output_dir outputs/ablation_no_constraint

echo "============================================"
echo "  Ablation 2: No rule slots"
echo "  (requires modified semantic JSONL)"
echo "============================================"
# Generate ablation JSONL files first:
# python scripts/step_d_make_ablation_data.py

accelerate launch --num_processes 8 scripts/step_c6_train_teacher.py \
    $COMMON_ARGS \
    --semantic_jsonl scripts/data/structured/ablation_no_rule.jsonl \
    --semantic_val_jsonl scripts/data/structured/ablation_no_rule_val.jsonl \
    --output_dir outputs/ablation_no_rule

echo "============================================"
echo "  Ablation 3: No interaction slots"
echo "============================================"
accelerate launch --num_processes 8 scripts/step_c6_train_teacher.py \
    $COMMON_ARGS \
    --semantic_jsonl scripts/data/structured/ablation_no_interact.jsonl \
    --semantic_val_jsonl scripts/data/structured/ablation_no_interact_val.jsonl \
    --output_dir outputs/ablation_no_interact

echo "Done! Run step_d_eval_subsets.py on each checkpoint for metrics."

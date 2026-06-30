#!/bin/bash
# Pyramid-Aware OBS pruning run script

set -e

echo "======================================"
echo "EVAR Pyramid-Aware OBS Pruning"
echo "======================================"

cd "$(dirname "$0")"
mkdir -p pruned_models

python prune.py \
    --model_depth 16 \
    --num_samples 5000 \
    --sparsity 0.4 \
    --minlayer 0 \
    --maxlayer 16 \
    --percdamp 0.01 \
    --weight_strategy exponential \
    --weight_factor 2.0 \
    --save_dir ./pruned_models \
    --model_name var_d16_0.4_sw_obs_exp2.pth \
    --seed 0 \
    --use_images \
    --imagenet_dir "/datasets/wangzefang/ImageNet-1K"

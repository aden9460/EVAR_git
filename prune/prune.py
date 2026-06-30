#!/usr/bin/env python3
"""
Pyramid-Aware OBS: VAR Model Scale-Weighted Pruning Script (v3)
尺度感知 OBS 剪枝脚本：多尺度归一化加权 + 流式校准 + 矩阵正定性保障

This script implements the Pyramid-Aware OBS pruning pipeline:
- Scale-Normalized Weighted Hessian Accumulation
- Streaming calibration with batch processing
- Support for Linear and Exponential weight decay strategies
- Global compensation with guaranteed positive definite Hessian
"""

import time
import os
import torch
import torch.nn as nn
import numpy as np
import argparse
from transformers import set_seed
import os.path as osp
import torch_pruning as tp
import sys
from pathlib import Path

# Add EVAR repo root to import shared models and utilities
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Disable default parameter initialization for faster speed
setattr(torch.nn.Linear, 'reset_parameters', lambda self: None)
setattr(torch.nn.LayerNorm, 'reset_parameters', lambda self: None)


def find_layers(module, layers=[nn.Conv2d, nn.Linear], name=''):
    """Recursively find all layers of specified types"""
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res


def get_module_by_name(layer, name):
    """Get module by name path (e.g., 'attn.proj')"""
    module = layer
    for attr in name.split('.'):
        module = getattr(module, attr)
    return module


class VARCatcher(nn.Module):
    """Catcher class to capture VAR block inputs for calibration"""
    def __init__(self, num_samples, seqlen, hidden_size, cache_dev='cuda', dtype=torch.float32):
        super().__init__()
        self.layer_inputs = torch.zeros(
            (num_samples, seqlen, hidden_size),
            dtype=dtype, device=cache_dev
        )
        self.row_idx = 0
        self.cache_dev = cache_dev

    def forward(self, x, cond_BD=None, attn_bias=None):
        """Capture input and interrupt forward pass"""
        batch_size = x.shape[0]

        # Handle batch input - store each sample in the batch
        if self.row_idx + batch_size <= self.layer_inputs.shape[0]:
            self.layer_inputs[self.row_idx:self.row_idx + batch_size] = x.detach()
            self.row_idx += batch_size
        else:
            # Handle last batch that might be smaller
            remaining = self.layer_inputs.shape[0] - self.row_idx
            if remaining > 0:
                self.layer_inputs[self.row_idx:self.row_idx + remaining] = x[:remaining].detach()
                self.row_idx += remaining

        raise ValueError("VARCatcher: Activation captured successfully")


def check_sparsity(model):
    """Check the sparsity of each layer and overall model"""
    layers = model.blocks
    count = 0
    total_params = 0

    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)

        sub_count = 0
        sub_params = 0
        for name in subset:
            W = subset[name].weight.data
            count += (W == 0).sum().item()
            total_params += W.numel()
            sub_count += (W == 0).sum().item()
            sub_params += W.numel()

        print(f"layer {i} sparsity {float(sub_count)/sub_params:.6f}")

    return float(count) / total_params


def load_var_model(model_depth, vae_ckpt_path, var_ckpt_path, device='cuda'):
    """Load VAR and VQVAE models"""
    from models import build_vae_var

    assert model_depth in {16, 20, 24, 30}, f"Invalid model_depth: {model_depth}"

    if not osp.exists(vae_ckpt_path):
        raise FileNotFoundError(f"VAE checkpoint not found: {vae_ckpt_path}")
    if not osp.exists(var_ckpt_path):
        raise FileNotFoundError(f"VAR checkpoint not found: {var_ckpt_path}")

    patch_nums = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)

    # Build models
    vae, var = build_vae_var(
        V=4096, Cvae=32, ch=160, share_quant_resi=4,
        device=device, patch_nums=patch_nums,
        num_classes=1000, depth=model_depth, shared_aln=False
    )

    # Load weights
    vae.load_state_dict(torch.load(vae_ckpt_path, map_location='cpu'), strict=True)
    var.load_state_dict(torch.load(var_ckpt_path, map_location='cpu'), strict=False)

    vae.eval()
    var.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    for p in var.parameters():
        p.requires_grad_(False)

    print(f'VAR-d{model_depth} model loaded successfully.')
    return vae, var


def get_scale_weights(strategy, factor, num_scales=10):
    """Generate weights for each scale based on strategy"""
    if strategy == 'constant':
        return [1.0] * num_scales
    elif strategy == 'linear':
        # Linear decay from factor down to 1.0
        return np.linspace(factor, 1.0, num_scales).tolist()
    elif strategy == 'exponential':
        # Exponential decay: factor^(num_scales-1-s)
        # s=0 (coarsest) gets factor^9, s=9 (finest) gets factor^0=1
        return [float(factor**(num_scales-1-s)) for s in range(num_scales)]
    elif strategy == 'direct_linear':
        # Direct linear decay from factor down to 0.2
        # factor is the start value (e.g., 2.0), end value is fixed at 0.2
        return np.linspace(factor, 0.2, num_scales).tolist()
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


@torch.no_grad()
def prepare_calibration_data(vae, num_samples, use_images=False, image_dir=None, final_reso=256):
    """准备校准数据"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if use_images:
        print("加载真实ImageNet图像并编码...")
        from utils.data import build_dataset

        num_classes, train_set, val_set = build_dataset(
            data_path=image_dir,
            final_reso=final_reso,
            hflip=False,
            mid_reso=1.125
        )
        dataset = val_set

        if num_samples <= len(dataset):
            step = len(dataset) // num_samples
            indices = torch.arange(0, len(dataset), step)[:num_samples]
        else:
            indices = torch.arange(len(dataset))

        calibration_labels = []
        calibration_tokens = []

        batch_size = 8
        for i in range(0, num_samples, batch_size):
            batch_indices = indices[i:min(i+batch_size, num_samples)]
            images = []
            labels = []

            for idx in batch_indices:
                img, label = dataset[int(idx)]
                images.append(img)
                labels.append(label)

            images = torch.stack(images).to(device)
            labels = torch.tensor(labels).to(device)

            gt_idx_Bl = vae.img_to_idxBl(images)
            x_BLCv = vae.quantize.idxBl_to_var_input(gt_idx_Bl)

            calibration_labels.append(labels)
            calibration_tokens.append(x_BLCv.cpu())

        calibration_labels = torch.cat(calibration_labels, dim=0)
        calibration_tokens = torch.cat(calibration_tokens, dim=0)
        return calibration_labels, calibration_tokens
    else:
        print("使用类别标签作为校准数据")
        calibration_labels = torch.arange(0, num_samples).cuda() % 1000
        return calibration_labels, None


def model_slimming(model, calibration_labels, calibration_tokens, args):
    """Execute Pyramid-Aware OBS pruning"""
    from evar_utils.pyramid_aware_obs import PyramidAwareOBS

    device = "cuda" if torch.cuda.is_available() else 'cpu'
    layers = model.blocks
    num_samples = len(calibration_labels)
    begin_ends = model.begin_ends
    scale_weights = get_scale_weights(args.weight_strategy, args.weight_factor, len(begin_ends))

    print("\n" + "="*60)
    print("Starting Pyramid-Aware OBS Pruning (v3)")
    print("="*60)
    print(f"Weight Strategy: {args.weight_strategy} (factor={args.weight_factor})")
    print(f"Scale Weights: {[f'{w:.2f}' for w in scale_weights]}")
    print(f"Calibration samples: {num_samples}")
    print("="*60 + "\n")

    t_start = time.time()

    # Phase 1: Collect initial representations
    print("Phase 1: Collecting initial layer inputs...")
    original_first_block = layers[0]
    var_catcher = VARCatcher(num_samples, 680, model.C, cache_dev=device)
    layers[0] = var_catcher

    batch_size = 20
    for batch_idx in range(0, num_samples, batch_size):
        end_idx = min(batch_idx + batch_size, num_samples)
        batch_labels = calibration_labels[batch_idx:end_idx]
        try:
            if calibration_tokens is not None:
                batch_tokens = calibration_tokens[batch_idx:end_idx].to(device)
                model(batch_labels, batch_tokens)
            else:
                for b in model.blocks[1:]: b.attn.kv_caching(True)
                dummy_tokens = torch.zeros(len(batch_labels), 679, model.vae_proxy[0].Cvae, device=device)
                model(batch_labels, dummy_tokens)
                for b in model.blocks[1:]: b.attn.kv_caching(False)
        except ValueError:
            pass

    layer_inputs = var_catcher.layer_inputs.clone()
    layers[0] = original_first_block
    del var_catcher
    torch.cuda.empty_cache()

    # Phase 2: Layer-by-layer pruning
    for i in range(len(layers)):
        print(f"\nProcessing Layer {i}/{len(layers)-1}")
        layer = layers[i].to(device)

        if args.minlayer <= i < args.maxlayer:
            all_module_dict = find_layers(layer)
            sequential = [["attn.proj", "ffn.fc2"]]

            for names in sequential:
                module_dict = {name: all_module_dict[name] for name in names}
                pruner_dict = {name: PyramidAwareOBS(module_dict[name], i, args) for name in module_dict}

                # Register hooks for weighted accumulation
                def add_batch_hook(name):
                    def func(_, inp, out):
                        # inp[0] is [B, 680, D]
                        pruner_dict[name].add_batch_weighted(inp[0].data, begin_ends, scale_weights)
                    return func

                handles = []
                for name in module_dict:
                    handles.append(module_dict[name].register_forward_hook(add_batch_hook(name)))

                # Collect activations in batches
                batch_size = 20
                for batch_idx in range(0, num_samples, batch_size):
                    end_idx = min(batch_idx + batch_size, num_samples)
                    batch_input = layer_inputs[batch_idx:end_idx]
                    batch_labels = calibration_labels[batch_idx:end_idx]
                    
                    cond_BD = model.class_emb(batch_labels)
                    cond_BD_or_gss = model.shared_ada_lin(cond_BD)
                    seq_len = batch_input.shape[1]
                    attn_bias = model.attn_bias_for_masking[:, :, :seq_len, :seq_len]

                    with torch.no_grad():
                        layer(x=batch_input, cond_BD=cond_BD_or_gss, attn_bias=attn_bias)

                for h in handles: h.remove()

                # Prune modules
                for name in ["attn.proj", "ffn.fc2"]:
                    sparsity = args.sparsity[i] if isinstance(args.sparsity, list) else args.sparsity
                    print(f"  Pruning {name} (sparsity={sparsity:.2f})...")
                    
                    idx = pruner_dict[name].struct_prune(
                        sparsity=sparsity,
                        percdamp=args.percdamp,
                        headsize=64 if name == "attn.proj" else 1,
                        layer_idx=i,
                    )
                    pruner_dict[name].free()

                    target_layer = get_module_by_name(model.blocks[i], name)
                    if name == "ffn.fc2":
                        target_layer_b = get_module_by_name(model.blocks[i], "ffn.fc1")
                        tp.prune_linear_in_channels(target_layer, idx.tolist())
                        tp.prune_linear_out_channels(target_layer_b, idx.tolist())
                    elif name == "attn.proj":
                        current_num_heads = model.blocks[i].attn.num_heads
                        new_num_heads = torch.round(torch.tensor(current_num_heads * (1 - sparsity))).int()
                        model.blocks[i].attn.num_heads = new_num_heads

                        idx_m = idx.to(dtype=torch.long)
                        keep_idxs = list(set(range(target_layer.in_features)) - set(idx.tolist()))

                        # Update biases and scale_mul
                        model.blocks[i].attn.q_bias = nn.Parameter(model.blocks[i].attn.q_bias.data[keep_idxs])
                        model.blocks[i].attn.register_buffer('zero_k_bias', model.blocks[i].attn.zero_k_bias.data[keep_idxs])
                        model.blocks[i].attn.v_bias = nn.Parameter(model.blocks[i].attn.v_bias.data[keep_idxs])

                        removed_heads = set((idx_m // 64).tolist())
                        keep_heads = sorted(list(set(range(current_num_heads)) - removed_heads))
                        old_scale_mul = model.blocks[i].attn.scale_mul_1H11.data
                        model.blocks[i].attn.scale_mul_1H11 = nn.Parameter(old_scale_mul[0, keep_heads, 0, 0].view(1, -1, 1, 1), requires_grad=True)

                        tp.prune_linear_in_channels(target_layer, idx.tolist())
                        target_layer_b = get_module_by_name(model.blocks[i], "attn.mat_qkv")
                        hidden = current_num_heads * 64
                        rm_qkv = torch.cat([idx_m, idx_m + hidden, idx_m + 2*hidden], dim=0)
                        tp.prune_linear_out_channels(target_layer_b, torch.unique(rm_qkv).tolist())

                del pruner_dict
                torch.cuda.empty_cache()

        # Update layer_inputs for next layer
        batch_size = 20
        for batch_idx in range(0, num_samples, batch_size):
            end_idx = min(batch_idx + batch_size, num_samples)
            batch_input = layer_inputs[batch_idx:end_idx]
            batch_labels = calibration_labels[batch_idx:end_idx]
            cond_BD = model.class_emb(batch_labels)
            cond_BD_or_gss = model.shared_ada_lin(cond_BD)
            
            current_num_heads = layer.attn.num_heads if hasattr(layer.attn, 'num_heads') else model.num_heads
            attn_bias = model.attn_bias_for_masking[:, :current_num_heads, :batch_input.shape[1], :batch_input.shape[1]]

            with torch.no_grad():
                layer_output = layer(x=batch_input, cond_BD=cond_BD_or_gss, attn_bias=attn_bias)
                layer_inputs[batch_idx:end_idx] = layer_output

        layers[i] = layer.cpu()
        torch.cuda.empty_cache()

    print(f"\nPruning completed in {time.time() - t_start:.2f}s")
    return model


def main(args):
    vae_ckpt = args.vae_ckpt if args.vae_ckpt else f'/home/wangzefang/Project/AR/model_zoo/vae_ch160v4096z32.pth'
    var_ckpt = args.var_ckpt if args.var_ckpt else f'/home/wangzefang/Project/AR/model_zoo/var_d{args.model_depth}.pth'
    vae, var = load_var_model(args.model_depth, vae_ckpt, var_ckpt, device='cuda')

    # Print initial model statistics
    total_params = sum(p.numel() for p in var.parameters()) / 1e6
    print(f"Initial model parameters: {total_params:.2f}M")

    calibration_labels, calibration_tokens = prepare_calibration_data(vae, args.num_samples, use_images=args.use_images, image_dir=args.imagenet_dir)
    
    var = model_slimming(var, calibration_labels, calibration_tokens, args)
    
    # Print pruned model statistics
    pruned_params = sum(p.numel() for p in var.parameters()) / 1e6
    print(f"\nFinal model parameters: {pruned_params:.2f}M")
    print(f"Parameter reduction: {(1 - pruned_params/total_params)*100:.2f}%")

    check_sparsity(var)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        torch.save(var.state_dict(), os.path.join(args.save_dir, args.model_name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pyramid-Aware OBS Pruning")
    parser.add_argument("--model_depth", type=int, default=16)
    parser.add_argument("--vae_ckpt", type=str, default="")
    parser.add_argument("--var_ckpt", type=str, default="")
    parser.add_argument("--num_samples", type=int, default=256)
    parser.add_argument("--use_images", action="store_true")
    parser.add_argument("--imagenet_dir", type=str, default="")
    parser.add_argument("--sparsity", type=float, default=0.2)
    parser.add_argument("--minlayer", type=int, default=0)
    parser.add_argument("--maxlayer", type=int, default=16)
    parser.add_argument("--percdamp", type=float, default=0.01)
    parser.add_argument("--weight_strategy", type=str, default="exponential", choices=["constant", "linear", "exponential", "direct_linear"])
    parser.add_argument("--weight_factor", type=float, default=2.0, help="Base for exponential or start for linear")
    parser.add_argument("--prune_method", type=str, default="pyramid_aware_obs")
    parser.add_argument("--no_compensate", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default="./pruned_models")
    parser.add_argument("--model_name", type=str, default="var_sw_obs.pth")

    args = parser.parse_args()
    set_seed(args.seed)
    main(args)

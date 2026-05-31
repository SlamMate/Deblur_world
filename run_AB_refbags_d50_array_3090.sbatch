#!/bin/bash
#SBATCH --job-name=AB_refbags_d50_arr
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_refbags_d50_arr_%A_%a.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_refbags_d50_arr_%A_%a.err

# refbags = BAGS-faithful final_refine loss:
#   loss = (1-λ_dssim)·L1(image, gt) + λ_dssim·(1-SSIM)        # upstream BAGS main loss
#        + BAGS_LAMBDA_DEPTH · L1(depth, mono_depth)             # BAGS-SLAM mono-depth aux at 0.001 slot
# BPN depth-blur change REVERTED (caused mapping regression). Densify/reset
# cycle from refdense retained (also matches BAGS upstream schedule).
set -eo pipefail
mkdir -p /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-LP64}"
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export LD_LIBRARY_PATH="$_ENV/lib/python3.10/site-packages/open3d:$_ENV/lib:${LD_LIBRARY_PATH:-}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/.cache/transformers}"
export HF_HOME="${HF_HOME:-/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/.cache/huggingface}"
mkdir -p "$TRANSFORMERS_CACHE" "$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export UNBLUR_SKIP_NR_IQA=1
export UNBLUR_AA_MIN_PX=0.5

SCENES=(blurbasket blurbuick blurcoffee blurdecoration blurgirl blurheron blurparterre blurpuppet blurstair)
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
CONFIG=configs/deblur_nerf_motion/${SCENE}_AB_refbags_d50.yaml

echo "[$(date)] arr=$SLURM_ARRAY_TASK_ID scene=$SCENE node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
python -c "
import sys, numpy as np; sys.path.insert(0, '.')
from src.mapper import Mapper
import torch
class _M:
    BAGS_LAMBDA_DSSIM = 0.2
    BAGS_LAMBDA_DEPTH = 0.001
    config = {'mapping':{'Training':{'alpha':0.95}}}
    _bags_refine_loss = Mapper._bags_refine_loss
class _VP:
    def __init__(self):
        self.original_image = torch.rand(3,32,32,device='cuda')
        self.depth = np.random.rand(32,32).astype('float32')
        self.is_valid = True
mp = _M(); vp = _VP()
img = torch.rand(3,32,32,device='cuda',requires_grad=True)
dep = torch.rand(1,32,32,device='cuda',requires_grad=True)
out = mp._bags_refine_loss(img, dep, vp)
out.backward()
assert img.grad is not None and dep.grad is not None and img.grad.abs().sum() > 0 and dep.grad.abs().sum() > 0
# Verify depth term weight = 0.001
img.grad = None; dep.grad = None
out_no_dep = (1-0.2)*(img - vp.original_image).abs().mean() + 0.2*(1.0 - __import__('thirdparty.gaussian_splatting.utils.loss_utils', fromlist=['ssim']).ssim(img, vp.original_image))
print(f'REFBAGS_D50_HOOK_OK loss={out.item():.6f}  rgb-only={out_no_dep.item():.6f}  depth-aux-contrib={(out.item()-out_no_dep.item()):.6f}')
"

echo "[$(date)] running refbags_d50: $CONFIG"
python run.py "$CONFIG"
echo "[$(date)] done scene=$SCENE"

#!/bin/bash
#SBATCH --job-name=AB_refloss_arr
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_refloss_arr_%A_%a.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_refloss_arr_%A_%a.err

# refloss = refdense (live filter_3D + UNBLUR_AA_MIN_PX + densify/prune/reset
# cycle in final_refine) PLUS pure BAGS upstream loss in final_refine:
#   (1-λ_dssim)*L1(image, gt) + λ_dssim*(1-SSIM(image, gt))
# Removes the phantom 0.0055*|opacity| reg and the SSIM double-count vs the
# layered BAGS-SLAM mapping loss. Everything else (densify/reset cycle, mip
# splatting, AA floor) identical to refdense to isolate the loss-fix effect.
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
CONFIG=configs/deblur_nerf_motion/${SCENE}_AB_refloss.yaml

echo "[$(date)] arr=$SLURM_ARRAY_TASK_ID scene=$SCENE node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
python -c "
import sys; sys.path.insert(0, '.')
from src.mapper import Mapper
assert hasattr(Mapper, '_bags_refine_loss'),  'refine loss hook missing'
assert hasattr(Mapper, '_bags_refine_densify_step'), 'refine densify hook missing'
import torch, numpy as np
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
class _M:
    BAGS_LAMBDA_DSSIM = 0.2
    config = {'mapping':{'Training':{'alpha':0.95}}}
    _bags_refine_loss = Mapper._bags_refine_loss
class _VP:
    def __init__(self):
        self.original_image = torch.rand(3,32,32)
        self.depth = np.random.rand(32,32).astype('float32')
        self.is_valid = True
torch.manual_seed(0)
mp = _M(); vp = _VP()
img = torch.rand(3,32,32,device=dev,requires_grad=True)
dep = torch.rand(1,32,32,device=dev,requires_grad=True)
out = mp._bags_refine_loss(img, dep, vp)
out.backward()
assert img.grad is not None and dep.grad is not None and img.grad.abs().sum() > 0 and dep.grad.abs().sum() > 0, 'grad did not propagate through RGB+depth loss'
print(f'REFLOSS_HOOK_OK loss={out.item():.6f} (RGB+depth grads propagate)')
"

echo "[$(date)] running refloss: $CONFIG"
python run.py "$CONFIG"
echo "[$(date)] done scene=$SCENE"

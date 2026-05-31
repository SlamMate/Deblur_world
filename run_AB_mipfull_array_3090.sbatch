#!/bin/bash
#SBATCH --job-name=AB_mipfull_arr
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_mipfull_arr_%A_%a.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_mipfull_arr_%A_%a.err

# Mip-splatting "full" pass: combines
#   (1) live filter_3D recompute on every densify (already in mapper.py)
#   (2) UNBLUR_AA_MIN_PX=0.5 hard screen-space scale floor (anti-speck)
#   (3) BAGS upstream refinement extras: SSIM + opacity_reg added to loss
#       inside final_refine (paper defaults λ_dssim=0.2, λ_opacity=0.0055)
# Compare to mipsplat-array 172133 (which has only (1)) and the prior
# libA-AA baseline (which has none of these).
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

# Hard sub-pixel scale floor (anti-speck): the prior working fix that the
# 3D filter alone can't fully replace. 0.5 px is enough to push every
# Gaussian above the single-pixel aliasing threshold.
export UNBLUR_AA_MIN_PX=0.5

SCENES=(blurbasket blurbuick blurcoffee blurdecoration blurgirl blurheron blurparterre blurpuppet blurstair)
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
CONFIG=configs/deblur_nerf_motion/${SCENE}_AB_mipfull.yaml

echo "[$(date)] arr=$SLURM_ARRAY_TASK_ID scene=$SCENE node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "  UNBLUR_AA_MIN_PX=$UNBLUR_AA_MIN_PX"
python -c "
import torch, diff_gaussian_rasterization
print('cap', torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))
import sys; sys.path.insert(0, '.')
from thirdparty.gaussian_splatting.scene.gaussian_model import GaussianModel
assert hasattr(GaussianModel, 'compute_3D_filter'), 'mip-splatting missing'
print('MIPFULL_KERNEL_OK')
"

echo "[$(date)] running mipfull: $CONFIG"
python run.py "$CONFIG"
echo "[$(date)] done scene=$SCENE"

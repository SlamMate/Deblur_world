#!/bin/bash
#SBATCH --job-name=AB_mipsplat_arr
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_mipsplat_arr_%A_%a.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_mipsplat_arr_%A_%a.err

# Mip-splatting 9-scene sweep on Deblur-NeRF motion (blurball runs in the
# separate single smoke 172066). rtx_3090 24GB is comfortable -- smoke
# 172066 peaked at 5.7GB. all-partition has no 2-job cap, so this array
# parallelizes naturally.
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
# Hard sub-pixel scale floor (the prior working anti-speck fix). Forces each
# Gaussian's effective scaling to be >= 0.5 pixels at its view depth. Acts as
# a belt-and-braces companion to the 3D filter while the 2D filter (kernel_size
# in rasterizer settings) is not yet wired into the libA-aa-pose .so.
export UNBLUR_AA_MIN_PX=0.5

SCENES=(blurbasket blurbuick blurcoffee blurdecoration blurgirl blurheron blurparterre blurpuppet blurstair)
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
CONFIG=configs/deblur_nerf_motion/${SCENE}_AB_mipsplat.yaml

echo "[$(date)] arr=$SLURM_ARRAY_TASK_ID scene=$SCENE node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
python -c "
import torch, diff_gaussian_rasterization
print('cap', torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))
import sys; sys.path.insert(0, '.')
from thirdparty.gaussian_splatting.scene.gaussian_model import GaussianModel
assert hasattr(GaussianModel, 'compute_3D_filter'), 'mip-splatting missing'
print('MIPSPLAT_KERNEL_OK')
"

echo "[$(date)] running mipsplat: $CONFIG"
python run.py "$CONFIG"
echo "[$(date)] done scene=$SCENE"

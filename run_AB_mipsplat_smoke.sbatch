#!/bin/bash
#SBATCH --job-name=AB_mipsplat_smoke
#SBATCH --partition=all6000
#SBATCH --account=all6000users
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_mipsplat_smoke_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_mipsplat_smoke_%j.err

# Mip-splatting smoke: libA-AA fork now has filter_3D + get_*_with_3D_filter
# accessors, wired into render() and render_virtual(). compute_3D_filter is
# called once at the start of final_refine. Goal: see a positive ΔPSNR vs
# the prior libA-AA baseline (29.82 post-refine on blurball).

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

SCENE=blurball
CONFIG=configs/deblur_nerf_motion/${SCENE}_AB_mipsplat.yaml

echo "[$(date)] mipsplat smoke scene=$SCENE node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
python -c "
import torch, diff_gaussian_rasterization
import sys; sys.path.insert(0, '.')
print('cap', torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))
print('gauss so:', diff_gaussian_rasterization._C.__file__)
from thirdparty.gaussian_splatting.scene.gaussian_model import GaussianModel
assert hasattr(GaussianModel, 'compute_3D_filter'), 'mip-splatting machinery missing'
print('MIPSPLAT_KERNEL_OK')
"

echo "[$(date)] running mipsplat: $CONFIG"
python run.py "$CONFIG"
echo "[$(date)] done"

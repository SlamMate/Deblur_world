#!/bin/bash
#SBATCH --job-name=AB_baseline_blurball
#SBATCH --partition=all6000
#SBATCH --account=all6000users
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM/logs/AB_baseline_blurball_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM/logs/AB_baseline_blurball_%j.err

set -eo pipefail
mkdir -p logs
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-LP64}"
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam
export LD_LIBRARY_PATH="$_ENV/lib/python3.10/site-packages/open3d:$_ENV/lib:${LD_LIBRARY_PATH:-}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM/.cache/transformers}"
export HF_HOME="${HF_HOME:-/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM/.cache/huggingface}"
mkdir -p "$TRANSFORMERS_CACHE" "$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export UNBLUR_SKIP_NR_IQA=1

echo "[$(date)] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
python -c "import torch; print('cap', torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0)); import diff_gaussian_rasterization; print('rasterizer:', diff_gaussian_rasterization._C.__file__)"

CONFIG=configs/deblur_nerf_motion/blurball_AB_baseline.yaml
echo "[$(date)] running BASELINE: $CONFIG"
python run.py "$CONFIG"
echo "[$(date)] done"

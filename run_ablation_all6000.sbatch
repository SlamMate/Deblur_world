#!/bin/bash
#SBATCH --job-name=mcd_ablation
#SBATCH --partition=all6000
#SBATCH --account=all6000users
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/mcd_ablation_%j.out
#SBATCH --error=logs/mcd_ablation_%j.err

set -eo pipefail
mkdir -p logs
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-LP64}"
# all6000 (headless) compute nodes lack a system libGL.so.1 (the `all`/rtx_3090
# nodes have one, which is why open3d imports fine there). open3d ships its own
# libGL.so.1 in its package dir; putting that dir on LD_LIBRARY_PATH lets the
# bundled libGL resolve -- all its other deps (libX11/libdrm/libglapi/...) ARE
# present on the all6000 node. Verified via scripts/o3d_diag.sh (job 168707).
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam
export LD_LIBRARY_PATH="$_ENV/lib/python3.10/site-packages/open3d:$_ENV/lib:${LD_LIBRARY_PATH:-}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM/.cache/transformers}"
export HF_HOME="${HF_HOME:-/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM/.cache/huggingface}"
mkdir -p "$TRANSFORMERS_CACHE" "$HF_HOME"
# 48 GB card: keep the friendlier allocator (harmless) and still skip the
# LLaMA-based QAlign NR-IQA (not needed for an ATE + qualitative ablation;
# PSNR/SSIM/LPIPS are still computed).
# task #22: deblur_fail at end-of-sequence builds one combined loss_mapping
# graph across the whole kf-opt window (6 consecutive deblur_fail frames x 7
# virtual-cam differentiable renders + blur model, ~1.9M Gaussians) -> ~40 GB,
# OOM'd by only ~20 MiB. NOTE: tried expandable_segments:True here (torch
# 2.2.0+cu121) -> this build's CachingAllocator parser rejects it
# ("Unrecognized CachingAllocator option") and aborts at cuda_init. Reverted
# to the known-good value. The marginal-OOM relief instead comes from removing
# the task#20 RASTER-DIAG isfinite scan (its isfinite(shs) was a ~90 MB
# transient at ~1.9M Gaussians, allocated at the exact failing call site).
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export UNBLUR_SKIP_NR_IQA=1

echo "[$(date)] node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
python -c "import torch; print('cap', torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))"

CONFIG="${1:?usage: sbatch run_ablation_all6000.sbatch <config.yaml>}"
shift || true
echo "[$(date)] running: $CONFIG $*"
python run.py "$CONFIG" "$@"
echo "[$(date)] done"

#!/bin/bash
#SBATCH --job-name=AB_f3d_none
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_f3d_none_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_f3d_none_%j.err

# Fallback single-variant sbatch in case the 4-variant ablation (173203) gets
# killed by the 2:30 budget before reaching BAGS_REFINE_FILTER_3D=none.
# Submit ONLY if the 'none' variant is missing from the ablation results.
set -eo pipefail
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
export BAGS_REFINE_DENSIFY=0

CKPT=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/output_ckpt_smoke_AB/blurbasket_before_refine.pt
SRC_DIR=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/output_ckpt_smoke_AB/normal/blurbasket
test -f "$CKPT" || { echo "[FATAL] ckpt missing"; exit 1; }
DST=output_ckpt_smoke_AB/replay_f3d_none/blurbasket
rm -rf output_ckpt_smoke_AB/replay_f3d_none
mkdir -p "$DST"
ln -sfn "$SRC_DIR/mono_priors" "$DST/mono_priors"
echo "[$(date)] === BAGS_REFINE_FILTER_3D=none ==="
BAGS_REFINE_FILTER_3D=none python replay_refine.py configs/deblur_nerf_motion/blurbasket_AB_replay_f3d_none.yaml "$CKPT"
echo "[$(date)] done"

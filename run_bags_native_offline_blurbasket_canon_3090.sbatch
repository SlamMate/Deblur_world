#!/bin/bash
#SBATCH --job-name=BAGScanon
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/BAGScanon_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/BAGScanon_%j.err
# Fully-canonical BAGS settings (modulo SH=3 + multi-res ramp which are
# blocked by the warm ckpt's empty _features_rest and single-res BPN):
#   lr_scale=1.0 (canonical xyz/feat/opa/scl/rot lrs)
#   densify on (canonical interval=100 until=15000)
#   opacity_reset_interval=3000 (canonical)
#   KERLR=5e-4 (canonical BPN lr)
#   sharp_weight=1.0 (canonical BAGS has no per-frame weighting)
#   no depth aux, no trainable exposure (neither in canonical BAGS)
#   BPN on (canonical's blur-kernel composite branch)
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
export CUDA_LAUNCH_BLOCKING=1
export KERLR=5e-4
CKPT=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/output_ckpt_smoke_AB/blurbasket_before_refine.pt
SRC_DIR=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/output_ckpt_smoke_AB/normal/blurbasket
DST=output_bags_native_canon/blurbasket/blurbasket
rm -rf output_bags_native_canon/blurbasket
mkdir -p "$DST"
ln -sfn "$SRC_DIR/mono_priors" "$DST/mono_priors"
python run_bags_native_offline.py \
    configs/deblur_nerf_motion/blurbasket_bags_native_canon.yaml \
    "$CKPT" --iters 26000 --densify_until 15000 --opacity_reset_interval 3000 \
    --lr_scale 1.0 --use_blur_kernel \
    --eval_iters 5000,10000,15000,20000

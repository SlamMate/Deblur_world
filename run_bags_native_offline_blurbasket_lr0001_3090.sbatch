#!/bin/bash
#SBATCH --job-name=BAGSnat_lr1e3
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/BAGSnat_lr1e3_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/BAGSnat_lr1e3_%j.err

# canonical BAGS train (no-kernel, no-densify, lr_scale=0.001 -- 10x softer
# than the failed lr_scale=0.01 attempts). Multi-eval at 5K/10K/15K/20K/26K
# to see if there's a sweet spot before the warm-state collapse, or if PSNR
# was already degrading from iter 1. GT = EVSSM-deblurred KFs.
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

CKPT=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/output_ckpt_smoke_AB/blurbasket_before_refine.pt
SRC_DIR=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/output_ckpt_smoke_AB/normal/blurbasket
test -f "$CKPT" || { echo "[FATAL] ckpt missing at $CKPT"; exit 1; }
test -d "$SRC_DIR/mono_priors/depths" || { echo "[FATAL] mono_priors missing at $SRC_DIR"; exit 1; }

DST=output_bags_native_lr1e3/blurbasket/blurbasket
rm -rf output_bags_native_lr1e3/blurbasket
mkdir -p "$DST"
ln -sfn "$SRC_DIR/mono_priors" "$DST/mono_priors"

echo "[$(date)] === canonical BAGS (lr_scale=0.001, multi-eval) on blurbasket ==="
python run_bags_native_offline.py \
    configs/deblur_nerf_motion/blurbasket_bags_native_lr1e3.yaml \
    "$CKPT" \
    --iters 26000 \
    --no_densify \
    --lr_scale 0.001 \
    --eval_iters 5000,10000,15000,20000

echo "[$(date)] === RESULT trajectory ==="
python -c "
import json, os
base = 'output_bags_native_lr1e3/blurbasket/blurbasket/psnr'
def p(tag, path):
    if os.path.exists(path):
        with open(path) as f: d = json.load(f)
        print(f'  {tag:35s} mean_psnr = {d[\"mean_psnr\"]:.3f}')
    else:
        print(f'  {tag:35s} MISSING (crashed before this iter)')
print('  --- baselines ---')
p('A baseline (ours, dens ON)        ',  'output_ckpt_smoke_AB/normal/blurbasket/psnr/after_refine/final_result.json')
p('C f3d=both (ours, dens OFF)       ',  'output_ckpt_smoke_AB/replay_f3d_both/blurbasket/psnr/after_refine/final_result.json')
print('  --- canonical BAGS lr=0.001 trajectory ---')
for it in (5000, 10000, 15000, 20000):
    p(f'iter {it}                          ',  f'{base}/after_refine_{it}/final_result.json')
p('final (26000)                     ',  f'{base}/after_refine/final_result.json')
"
echo "[$(date)] done"

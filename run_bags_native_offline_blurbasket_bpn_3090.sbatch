#!/bin/bash
#SBATCH --job-name=BAGSnat_bpn
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/BAGSnat_bpn_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/BAGSnat_bpn_%j.err

# Phase 7b: canonical BAGS train.py + BPN composite branch (single-scale ss,
# ks_ss=3) seeded from our ckpt (with restore_bpn=True). GT stays EVSSM-
# deblurred per user. Compares against Phase 7 (no BPN) result of 25.78 PSNR.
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
DST=output_bags_native_bpn/blurbasket/blurbasket
rm -rf output_bags_native_bpn/blurbasket
mkdir -p "$DST"
ln -sfn "$SRC_DIR/mono_priors" "$DST/mono_priors"
python run_bags_native_offline.py \
    configs/deblur_nerf_motion/blurbasket_bags_native_bpn.yaml \
    "$CKPT" --iters 26000 --no_densify --lr_scale 0.001 \
    --use_blur_kernel \
    --eval_iters 5000,10000,15000,20000

echo "[$(date)] === RESULT comparison ==="
python -c "
import json, os
def p(tag, path):
    if os.path.exists(path):
        with open(path) as f: d = json.load(f)
        print(f'  {tag:60s} mean_psnr = {d[\"mean_psnr\"]:.3f}')
    else:
        print(f'  {tag:60s} MISSING')
print('  --- baselines ---')
p('A baseline (ours, dens ON)                ', 'output_ckpt_smoke_AB/normal/blurbasket/psnr/after_refine/final_result.json')
p('  before_refine (ckpt as-is)              ', 'output_ckpt_smoke_AB/normal/blurbasket/psnr/before_refine/final_result.json')
print('  --- canonical BAGS lr=1e-3, no BPN (Phase 7) ---')
for it in (5000,10000,15000,20000):
    p(f'  iter {it}                                ', f'output_bags_native_lr1e3/blurbasket/blurbasket/psnr/after_refine_{it}/final_result.json')
p('  final (26000)                           ', 'output_bags_native_lr1e3/blurbasket/blurbasket/psnr/after_refine/final_result.json')
print('  --- canonical BAGS lr=1e-3 + BPN composite (Phase 7b) ---')
for it in (5000,10000,15000,20000):
    p(f'  iter {it}                                ', f'output_bags_native_bpn/blurbasket/blurbasket/psnr/after_refine_{it}/final_result.json')
p('  final (26000)                           ', 'output_bags_native_bpn/blurbasket/blurbasket/psnr/after_refine/final_result.json')
"

#!/bin/bash
#SBATCH --job-name=BAGSval_blurball
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/BAGSval_blurball_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/BAGSval_blurball_%j.err

# Phase 7f validation: blurball
# 1) Online phase produces our before_refine ckpt + our refine baseline
# 2) Canonical BAGS offline on that ckpt (full canonical: lr=1.0, dens on,
#    opacity_reset=3000, KERLR=5e-4, BPN on, multi-scale kernel+res ramp)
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

CKPT=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/output_ckpt_smoke_AB/blurball_before_refine.pt
mkdir -p "$(dirname "$CKPT")"

echo "[$(date)] === PHASE A: online + our refine + ckpt save (blurball) ==="
BAGS_CKPT_SAVE="$CKPT" python run.py configs/deblur_nerf_motion/blurball_AB_ckpt_smoke.yaml
echo "[$(date)] PHASE A done; ckpt size: $(du -h "$CKPT" 2>/dev/null | cut -f1)"
test -f "$CKPT" || { echo "[FATAL] ckpt missing"; exit 1; }

echo "[$(date)] === PHASE B: canonical BAGS offline (full multi-scale) ==="
SRC_DIR=output_ckpt_smoke_AB/normal_blurball/blurball
DST=output_bags_native_canon_blurball/blurball/blurball
rm -rf output_bags_native_canon_blurball/blurball
mkdir -p "$DST"
ln -sfn "$(realpath "$SRC_DIR/mono_priors")" "$DST/mono_priors"

export CUDA_LAUNCH_BLOCKING=1
export KERLR=5e-4
python run_bags_native_offline.py \
    configs/deblur_nerf_motion/blurball_bags_native_canon.yaml \
    "$CKPT" --iters 26000 --densify_until 15000 --opacity_reset_interval 3000 \
    --lr_scale 1.0 --use_blur_kernel \
    --eval_iters 5000,10000,15000,20000

echo "[$(date)] === RESULTS COMPARISON ==="
python -c "
import json, os
def p(tag, path):
    if not os.path.exists(path): print(f'  {tag:55s} (missing)'); return
    d = json.load(open(path))
    print(f'  {tag:55s}  all={d[\"mean_psnr\"]:.3f}  sharp_only={d[\"mean_psnr_sharp_frames_only\"]:.3f}')
p('before_refine (ckpt as-is)',           'output_ckpt_smoke_AB/normal_blurball/blurball/psnr/before_refine/final_result.json')
p('our refine after_refine',              'output_ckpt_smoke_AB/normal_blurball/blurball/psnr/after_refine/final_result.json')
p('canonical BAGS (Phase 7e)',            '/psnr/after_refine/final_result.json')
"
echo "[$(date)] done"

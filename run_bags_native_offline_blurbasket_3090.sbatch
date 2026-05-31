#!/bin/bash
#SBATCH --job-name=BAGS_native_blurbasket
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/BAGS_native_blurbasket_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/BAGS_native_blurbasket_%j.err

# Run canonical BAGS train.py loop (single-res, no blur-kernel branch) on our
# before_refine.pt ckpt, supervised by EVSSM-deblurred kf RGBs that the ckpt
# already stores in cam.original_image. Loss = L1+SSIM(render, EVSSM_deblurred).
# Eval handed back to our eval_rendering for apples-to-apples PSNR.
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

CKPT=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/output_ckpt_smoke_AB/blurbasket_before_refine.pt
SRC_DIR=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/output_ckpt_smoke_AB/normal/blurbasket
test -f "$CKPT" || { echo "[FATAL] ckpt missing at $CKPT"; exit 1; }
test -d "$SRC_DIR/mono_priors/depths" || { echo "[FATAL] mono_priors missing at $SRC_DIR"; exit 1; }

DST=output_bags_native/blurbasket/blurbasket
rm -rf output_bags_native/blurbasket
mkdir -p "$DST"
ln -sfn "$SRC_DIR/mono_priors" "$DST/mono_priors"

echo "[$(date)] === canonical BAGS (no-kernel, no-densify, lr_scale=0.01) on blurbasket ==="
# Canonical BAGS lr (9.6e-4 xyz init) is calibrated for cold-start sparse-colmap
# init over 60k iters. On our warm 530k well-fit state it overshoots → NaN
# params → AA rasterizer illegal-access at iter ~3500 (jobs 173240, 173241).
# lr_scale=0.01 brings xyz lr to ~1e-5, in the same ballpark canonical BAGS
# itself uses at the END of its 60k schedule. Densify still OFF — adds another
# variable that we test separately if PSNR improves.
export CUDA_LAUNCH_BLOCKING=1
python run_bags_native_offline.py \
    configs/deblur_nerf_motion/blurbasket_bags_native.yaml \
    "$CKPT" \
    --iters 26000 \
    --no_densify \
    --lr_scale 0.01

echo "[$(date)] === RESULT vs prior phases ==="
python -c "
import json, os
def p(tag, path):
    if os.path.exists(path):
        with open(path) as f: d = json.load(f)
        print(f'  {tag:55s} mean_psnr = {d[\"mean_psnr\"]:.3f}')
    else:
        print(f'  {tag:55s} MISSING ({path})')
p('A  normal-run     (ours, densify ON)   ',  'output_ckpt_smoke_AB/normal/blurbasket/psnr/after_refine/final_result.json')
p('B  replay-same    (ours, densify ON)   ',  'output_ckpt_smoke_AB/replay_same/blurbasket/psnr/after_refine/final_result.json')
p('C  f3d=both       (ours, densify OFF)  ',  'output_ckpt_smoke_AB/replay_f3d_both/blurbasket/psnr/after_refine/final_result.json')
p('G  canonical-BAGS (deblurred GT)       ',  'output_bags_native/blurbasket/blurbasket/psnr/after_refine/final_result.json')
"
echo "[$(date)] done"

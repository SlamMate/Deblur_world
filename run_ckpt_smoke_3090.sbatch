#!/bin/bash
#SBATCH --job-name=AB_ckpt_smoke
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_ckpt_smoke_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_ckpt_smoke_%j.err

# 3-phase smoke for the before_refine checkpoint + replay path on blurbasket:
#   A) normal full run with BAGS_CKPT_SAVE=ckpt.pt (refbags-d50 settings,
#      densify ENABLED) -> produces the ckpt AND a normal after_refine PSNR
#   B) replay_refine.py with SAME settings (densify ENABLED) -> must match A
#      within CUDA non-determinism (validates the checkpoint round-trip)
#   C) replay_refine.py with BAGS_REFINE_DENSIFY=0 (refopt variant) -> the
#      densification-disabled refine, executed in ~5 min instead of 30
#
# Pass criteria:
#   - A_psnr exists; ckpt file exists (>50 MB)
#   - |A_psnr - B_psnr| < 0.15 (parity) — non-determinism floor seen earlier
#   - C_psnr can differ either way; just must execute to completion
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
mkdir -p "$(dirname "$CKPT")"

echo "[$(date)] PHASE A: full run + ckpt save (densify ENABLED, refbags-d50)"
BAGS_CKPT_SAVE="$CKPT" python run.py configs/deblur_nerf_motion/blurbasket_AB_ckpt_smoke.yaml
echo "[$(date)] PHASE A done; ckpt size: $(du -h "$CKPT" | cut -f1)"

echo "[$(date)] PHASE B: replay with SAME settings (densify ENABLED)"
unset BAGS_REFINE_DENSIFY   # explicit: densify ON (default)
python replay_refine.py configs/deblur_nerf_motion/blurbasket_AB_ckpt_replay_same.yaml "$CKPT"
echo "[$(date)] PHASE B done"

echo "[$(date)] PHASE C: replay with BAGS_REFINE_DENSIFY=0 (refopt variant)"
export BAGS_REFINE_DENSIFY=0
python replay_refine.py configs/deblur_nerf_motion/blurbasket_AB_ckpt_replay_refopt.yaml "$CKPT"
unset BAGS_REFINE_DENSIFY

echo "[$(date)] === RESULTS SUMMARY ==="
python -c "
import json, os
def p(tag, path):
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        print(f'  {tag:30s} after_refine mean_psnr = {d[\"mean_psnr\"]:.3f}')
    else:
        print(f'  {tag:30s} MISSING ({path})')

p('A  normal-run (densify ON) ', 'output_ckpt_smoke_AB/normal/blurbasket/psnr/after_refine/final_result.json')
p('B  replay-same (densify ON)', 'output_ckpt_smoke_AB/replay_same/blurbasket/psnr/after_refine/final_result.json')
p('C  replay-refopt (no densify)', 'output_ckpt_smoke_AB/replay_refopt/blurbasket/psnr/after_refine/final_result.json')
"
echo "[$(date)] smoke complete"

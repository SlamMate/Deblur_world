#!/bin/bash
#SBATCH --job-name=AB_ckpt_replay
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_ckpt_replay_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_ckpt_replay_%j.err

# Re-runs ONLY Phase B + Phase C from the original smoke against the existing
# /ivi/.../output_ckpt_smoke_AB/blurbasket_before_refine.pt (282 MB).
# Phase A's normal-run after_refine PSNR was 26.04 — Phase B (replay-same)
# must land within ~0.15 of that to validate the checkpoint round-trip.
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
echo "[$(date)] using existing ckpt: $(du -h "$CKPT" | cut -f1)"
echo "[$(date)] mono_priors source : $(ls $SRC_DIR/mono_priors/depths | wc -l) depth files"

# Clean stale outputs from prior failed attempts so eval JSON paths are fresh.
rm -rf output_ckpt_smoke_AB/replay_same output_ckpt_smoke_AB/replay_refopt

# final_refine calls `load_mono_depth(frame_idx, self.save_dir)` which reads
# `<save_dir>/mono_priors/depths/{idx}.npy` — those were produced during the
# online phase under SRC_DIR, but each replay uses a new save_dir. Symlink
# the mono_priors tree into each replay save_dir before running.
seed_save_dir() {
    local DST="$1"
    mkdir -p "$DST"
    ln -sfn "$SRC_DIR/mono_priors" "$DST/mono_priors"
}

REPLAY_SAME_DIR=output_ckpt_smoke_AB/replay_same/blurbasket
REPLAY_REFOPT_DIR=output_ckpt_smoke_AB/replay_refopt/blurbasket
seed_save_dir "$REPLAY_SAME_DIR"
seed_save_dir "$REPLAY_REFOPT_DIR"

echo "[$(date)] PHASE B: replay with SAME settings (densify ENABLED)"
unset BAGS_REFINE_DENSIFY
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
        with open(path) as f: d = json.load(f)
        print(f'  {tag:34s} mean_psnr = {d[\"mean_psnr\"]:.3f}')
    else:
        print(f'  {tag:34s} MISSING ({path})')
p('A  normal-run (densify ON) ',     'output_ckpt_smoke_AB/normal/blurbasket/psnr/after_refine/final_result.json')
p('B  replay-same (densify ON)',     'output_ckpt_smoke_AB/replay_same/blurbasket/psnr/after_refine/final_result.json')
p('C  replay-refopt (no densify)',   'output_ckpt_smoke_AB/replay_refopt/blurbasket/psnr/after_refine/final_result.json')
print()
print('  parity gate |A - B| < 0.15 PSNR to validate checkpoint round-trip')
"
echo "[$(date)] replay smoke complete"

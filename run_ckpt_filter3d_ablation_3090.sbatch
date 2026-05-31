#!/bin/bash
#SBATCH --job-name=AB_f3d_ablation
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_f3d_ablation_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_f3d_ablation_%j.err

# filter_3D ablation in final_refine, replayed from the existing blurbasket
# before_refine.pt (Phase 6 ckpt). 3 variants against the saved state:
#   start = canonical BAGS (compute_3D_filter once at refine start)
#   post  = only refresh AFTER the per-keyframe deformation loop
#   none  = skip both; refine renders with online-phase filter_3D
# 'both' baseline = Phase B replay-same = 25.691 (already in output_ckpt_smoke_AB/replay_same/).
# Each variant ~5 min, no online phase rerun. Total wall ≤ 30 min.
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
echo "[$(date)] ckpt: $(du -h "$CKPT" | cut -f1)"
echo "[$(date)] mono_priors: $(ls $SRC_DIR/mono_priors/depths | wc -l) depth files"

# Clean stale outputs
rm -rf output_ckpt_smoke_AB/replay_f3d_both \
       output_ckpt_smoke_AB/replay_f3d_start \
       output_ckpt_smoke_AB/replay_f3d_post \
       output_ckpt_smoke_AB/replay_f3d_none

seed_save_dir() {
    local DST="$1"
    mkdir -p "$DST"
    ln -sfn "$SRC_DIR/mono_priors" "$DST/mono_priors"
}
seed_save_dir output_ckpt_smoke_AB/replay_f3d_both/blurbasket
seed_save_dir output_ckpt_smoke_AB/replay_f3d_start/blurbasket
seed_save_dir output_ckpt_smoke_AB/replay_f3d_post/blurbasket
seed_save_dir output_ckpt_smoke_AB/replay_f3d_none/blurbasket

run_variant() {
    local MODE="$1"
    local CFG="$2"
    echo "[$(date)] === BAGS_REFINE_FILTER_3D=$MODE ==="
    BAGS_REFINE_FILTER_3D="$MODE" python replay_refine.py "$CFG" "$CKPT"
    echo "[$(date)] done variant=$MODE"
}

# Densify stays disabled across all four so we isolate the filter_3D effect
# (matches Phase C "refopt" intent — same densify regime as the 3 new variants).
export BAGS_REFINE_DENSIFY=0

run_variant both  configs/deblur_nerf_motion/blurbasket_AB_replay_f3d_both.yaml
run_variant start configs/deblur_nerf_motion/blurbasket_AB_replay_f3d_start.yaml
run_variant post  configs/deblur_nerf_motion/blurbasket_AB_replay_f3d_post.yaml
run_variant none  configs/deblur_nerf_motion/blurbasket_AB_replay_f3d_none.yaml

unset BAGS_REFINE_DENSIFY

echo "[$(date)] === RESULTS SUMMARY ==="
python -c "
import json, os
def p(tag, path):
    if os.path.exists(path):
        with open(path) as f: d = json.load(f)
        print(f'  {tag:42s} mean_psnr = {d[\"mean_psnr\"]:.3f}')
    else:
        print(f'  {tag:42s} MISSING ({path})')
print('  --- baselines (Phase A normal + Phase B replay-same, densify ON) ---')
p('A  normal-run    (f3d=both, dens=ON)',  'output_ckpt_smoke_AB/normal/blurbasket/psnr/after_refine/final_result.json')
p('B  replay-same   (f3d=both, dens=ON)',  'output_ckpt_smoke_AB/replay_same/blurbasket/psnr/after_refine/final_result.json')
print('  --- filter_3D ablation (all dens=OFF, replayed from same ckpt) ---')
p('C  f3d=both  (current default)       ',  'output_ckpt_smoke_AB/replay_f3d_both/blurbasket/psnr/after_refine/final_result.json')
p('D  f3d=start (canonical BAGS)        ',  'output_ckpt_smoke_AB/replay_f3d_start/blurbasket/psnr/after_refine/final_result.json')
p('E  f3d=post  (deform-refresh only)   ',  'output_ckpt_smoke_AB/replay_f3d_post/blurbasket/psnr/after_refine/final_result.json')
p('F  f3d=none  (no refresh in refine)  ',  'output_ckpt_smoke_AB/replay_f3d_none/blurbasket/psnr/after_refine/final_result.json')
print()
print('  Interpretation:')
print('    C-D delta = effect of my post-deformation refresh (over canonical BAGS)')
print('    C-F delta = total effect of *any* filter_3D refresh in final_refine')
print('    D-F delta = effect of canonical BAGS start-of-refine refresh alone')
print('    E-F delta = effect of post-deformation refresh alone')
"
echo "[$(date)] ablation complete"

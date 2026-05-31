#!/bin/bash
# Rollback A/B #1: turn OFF the libA-AA-added compute_3D_filter calls in
# online mapping (BAGS_ONLINE_FILTER_3D=0). Same configs/seed/data as the
# overnight sweep; only the env var changes.
#
# Picks 3 motion scenes whose before_refine sharp_PSNR is currently most
# below paper "Ours w/o ref." (28.22):
#   blurgirl     (before 22.25)
#   blurbasket   (before 25.64)
#   blurparterre (before 24.78)
# Outputs to output_rollback_f3doff/ so the live overnight sweep is undisturbed.
# Compare against output_overnight/motion_${scene}_online before_refine numbers.
set -eo pipefail
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
mkdir -p logs sbatch_rollback configs_rollback output_rollback_f3doff

submit_scene() {
    local SCENE="$1"
    local BASE="configs/deblur_nerf_motion/${SCENE}.yaml"
    cat > "configs_rollback/motion_${SCENE}_f3doff.yaml" <<EOF
inherit_from: ./${BASE}
data:
  output: ./output_rollback_f3doff/motion_${SCENE}_online
EOF
    cat > "sbatch_rollback/motion_${SCENE}_f3doff.sbatch" <<EOF
#!/bin/bash
#SBATCH --job-name=rb_f3doff_${SCENE}
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/RB_f3doff_${SCENE}_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/RB_f3doff_${SCENE}_%j.err
set -eo pipefail
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export MKL_INTERFACE_LAYER="\${MKL_INTERFACE_LAYER:-LP64}"
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export LD_LIBRARY_PATH="\$_ENV/lib/python3.10/site-packages/open3d:\$_ENV/lib:\${LD_LIBRARY_PATH:-}"
export TRANSFORMERS_CACHE="\${TRANSFORMERS_CACHE:-/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/.cache/transformers}"
export HF_HOME="\${HF_HOME:-/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/.cache/huggingface}"
mkdir -p "\$TRANSFORMERS_CACHE" "\$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export UNBLUR_SKIP_NR_IQA=1
export UNBLUR_AA_MIN_PX=0.5
# THE rollback knob — disables the libA-AA-added compute_3D_filter calls at
# mapper.py:498 (post-densify, init-mapper) and mapper.py:1221 (post-densify,
# main mapping loop). Refine-side filter_3D stays at default ("both").
export BAGS_ONLINE_FILTER_3D=0

echo "[\$(date)] === ROLLBACK f3doff motion/${SCENE} ==="
python run.py "configs_rollback/motion_${SCENE}_f3doff.yaml"

echo "[\$(date)] === RESULT motion/${SCENE} (f3doff) vs overnight (f3don) ==="
python -c "
import json, os, glob
def br(p):
    if not os.path.exists(p): return None
    try: return json.load(open(p))
    except Exception: return None
def show(tag, path):
    d = br(path)
    if d is None:
        print(f'  {tag:48s}  MISSING')
        return
    print(f'  {tag:48s}  sharp_psnr={d.get(\"mean_psnr_sharp_frames_only\",\"--\"):>7}  '
          f'sharp_lpips={d.get(\"mean_lpips_sharp_frames_only\",\"--\"):>7}  '
          f'all_psnr={d.get(\"mean_psnr\",\"--\"):>7}')
# rollback before_refine
rb_paths = sorted(glob.glob('output_rollback_f3doff/motion_${SCENE}_online/*/psnr/before_refine/final_result.json'))
on_paths = sorted(glob.glob('output_overnight/motion_${SCENE}_online/*/psnr/before_refine/final_result.json'))
print('  --- before_refine ---')
show('overnight (f3don, default)',  on_paths[0] if on_paths else '')
show('rollback  (f3doff, this run)', rb_paths[0] if rb_paths else '')
print('  --- after_refine ---')
rb_paths2 = sorted(glob.glob('output_rollback_f3doff/motion_${SCENE}_online/*/psnr/after_refine/final_result.json'))
on_paths2 = sorted(glob.glob('output_overnight/motion_${SCENE}_online/*/psnr/after_refine/final_result.json'))
show('overnight (f3don)',          on_paths2[0] if on_paths2 else '')
show('rollback  (f3doff)',         rb_paths2[0] if rb_paths2 else '')
print('  --- paper Ours-w/o-ref.: sharp_psnr=28.22  sharp_lpips=0.1053 ---')
"
EOF
    sbatch "sbatch_rollback/motion_${SCENE}_f3doff.sbatch"
}

for s in blurgirl blurbasket blurparterre; do
    submit_scene "$s"
done
echo "[done] queued 3 rollback sbatches (will wait behind the live overnight)."

#!/bin/bash
# Overnight job generator for Phase 7g: canonical BAGS on all scenes across
# 4 datasets. Per scene, queues a single sbatch that does:
#   1) Online phase with BAGS_CKPT_SAVE → produces our_refine + before_refine.pt
#   2) Canonical BAGS offline (lr=1.0, dens on, BPN on, multi-scale kernel+res)
#   3) Comparison table (our vs canonical) written to results dir
set -eo pipefail
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
mkdir -p logs configs_overnight sbatch_overnight results_overnight

submit_scene() {
    local DATASET_TAG="$1"        # motion|defocus|replica|tum
    local SCENE_TAG="$2"           # short scene tag (filesystem-safe)
    local BASE_CONFIG="$3"         # e.g., configs/deblur_nerf_motion/blurbasket.yaml
    local CKPT_NAME="${DATASET_TAG}_${SCENE_TAG}_before_refine.pt"

    # ckpt-save config (run.py)
    cat > "configs_overnight/${DATASET_TAG}_${SCENE_TAG}_ckpt.yaml" <<EOF
inherit_from: ./${BASE_CONFIG}
data:
  output: ./output_overnight/${DATASET_TAG}_${SCENE_TAG}_online
EOF
    # canonical-bags-offline config
    cat > "configs_overnight/${DATASET_TAG}_${SCENE_TAG}_canon.yaml" <<EOF
inherit_from: ./${BASE_CONFIG}
data:
  output: ./output_overnight/${DATASET_TAG}_${SCENE_TAG}_canon
EOF
    cat > "sbatch_overnight/${DATASET_TAG}_${SCENE_TAG}.sbatch" <<EOF
#!/bin/bash
#SBATCH --job-name=on_${DATASET_TAG}_${SCENE_TAG}
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/ON_${DATASET_TAG}_${SCENE_TAG}_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/ON_${DATASET_TAG}_${SCENE_TAG}_%j.err
set -eo pipefail
mkdir -p /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs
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

CKPT=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/output_overnight/${CKPT_NAME}
mkdir -p "\$(dirname "\$CKPT")"

echo "[\$(date)] === ONLINE ${DATASET_TAG}/${SCENE_TAG} ==="
BAGS_CKPT_SAVE="\$CKPT" python run.py "configs_overnight/${DATASET_TAG}_${SCENE_TAG}_ckpt.yaml"
test -f "\$CKPT" || { echo "[FATAL] ckpt missing"; exit 1; }

# Find online output dir (varies by config 'scene')
SRC_DIR=\$(find output_overnight/${DATASET_TAG}_${SCENE_TAG}_online -maxdepth 2 -type d -name "mono_priors" 2>/dev/null | head -1 | xargs dirname)
if [ -z "\$SRC_DIR" ]; then echo "[FATAL] can't find online mono_priors"; exit 1; fi
DST_PARENT=output_overnight/${DATASET_TAG}_${SCENE_TAG}_canon
DST="\$DST_PARENT/\$(basename "\$SRC_DIR")"
rm -rf "\$DST_PARENT"
mkdir -p "\$DST"
ln -sfn "\$(realpath "\$SRC_DIR/mono_priors")" "\$DST/mono_priors"

echo "[\$(date)] === CANONICAL BAGS OFFLINE ${DATASET_TAG}/${SCENE_TAG} ==="
export CUDA_LAUNCH_BLOCKING=1
export KERLR=5e-4
python run_bags_native_offline.py \\
    "configs_overnight/${DATASET_TAG}_${SCENE_TAG}_canon.yaml" \\
    "\$CKPT" --iters 26000 --densify_until 15000 --opacity_reset_interval 3000 \\
    --lr_scale 1.0 --use_blur_kernel

echo "[\$(date)] === RESULT ${DATASET_TAG}/${SCENE_TAG} ==="
python -c "
import json, os
def pl(tag, path):
    if not os.path.exists(path): print(f'  {tag:35s} (missing {path})'); return
    d = json.load(open(path))
    print(f'  {tag:35s} all_psnr={d.get(\"mean_psnr\",-1):.3f}  sharp_psnr={d.get(\"mean_psnr_sharp_frames_only\",-1):.3f}  sharp_lpips={d.get(\"mean_lpips_sharp_frames_only\",-1):.4f}')
pl('our refine after_refine',   '\$SRC_DIR/psnr/after_refine/final_result.json')
pl('canonical BAGS (Phase 7e)', '\$DST/psnr/after_refine/final_result.json')
" | tee "results_overnight/${DATASET_TAG}_${SCENE_TAG}.txt"
echo "[\$(date)] DONE ${DATASET_TAG}/${SCENE_TAG}"
EOF
    sbatch "sbatch_overnight/${DATASET_TAG}_${SCENE_TAG}.sbatch"
}

# motion: 10 scenes (skip basket=done, ball+girl=running)
for s in blurbuick blurcoffee blurdecoration blurheron blurparterre blurpuppet blurstair; do
    submit_scene motion "$s" "configs/deblur_nerf_motion/${s}.yaml"
done
# defocus: 11 scenes
for s in defocusbush defocuscake defocuscaps defocuscisco defocuscoral defocuscupcake defocuscups defocusdaisy defocussausage defocusseal defocustools; do
    submit_scene defocus "$s" "configs/deblur_nerf_defocus/${s}.yaml"
done
# replica: 5 scenes (file name = roomN or officeN, dataset dir = room_N or office_N)
declare -A REPLICA_MAP=( [room0]=room_0 [room1]=room_1 [room2]=room_2 [office3]=office_3 [office4]=office_4 )
for s in room0 room1 room2 office3 office4; do
    submit_scene replica "$s" "configs/ReplicaBlurry/${s}.yaml"
done
# tum: 3 scenes
for s in freiburg1_desk freiburg2_xyz freiburg3_office; do
    submit_scene tum "$s" "configs/TUM_RGBD/${s}.yaml"
done
echo "=== queued ==="
squeue -u qzhang -h | wc -l

#!/bin/bash
# Phase 9 overnight: canonical Unblur-SLAM online + canon-BAGS offline refine
# on all 10 motion + 11 defocus Deblur-NeRF scenes.
#
# Per scene, ONE sbatch chains:
#   Stage A — canonical Unblur-SLAM (env splat-slam) online + ckpt save +
#             before_refine eval + skip canonical's own refine (saves ~30 min).
#   Stage B — libA-AA run_bags_native_offline.py (env splat-slam1) with the
#             Phase 7e canonical-BAGS recipe (lr=1.0, dens on, BPN, multi-scale
#             kernel + res ramp). UNBLUR_RENDERER_REVERT=1 + UNBLUR_AA_MIN_PX=0
#             so the renderer behaves canonically — required because the
#             canonical online phase produces sub-1e-6 m gaussians that crash
#             the libA-AA AA rasterizer at the 1/4-res multi-scale stage
#             (verified during Phase 9 blurbasket smoke; cf. job 175303 vs 175366).
#
# blurbasket is SKIPPED here — Stage A done (175303) and Stage B retry already
# in flight (175366) at submission time.
set -eo pipefail

CANON=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
LIB=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
mkdir -p $LIB/logs $LIB/sbatch_phase9 $LIB/configs_phase9 \
         $CANON/output_phase9_canon_online \
         $LIB/output_phase9_canon_offline

submit_scene() {
    local DS_TAG="$1"           # motion | defocus
    local SCENE="$2"
    local DS_DIR="deblur_nerf_${DS_TAG}"
    local CKPT="$CANON/output_phase9_canon_online/${SCENE}_before_refine.pt"

    cat > "$CANON/configs/${DS_DIR}/${SCENE}_phase9.yaml" <<EOF
inherit_from: ./configs/${DS_DIR}/${SCENE}.yaml
data:
  output: ./output_phase9_canon_online/${SCENE}
EOF
    cat > "$LIB/configs_phase9/${DS_TAG}_${SCENE}_canon.yaml" <<EOF
inherit_from: ./configs/${DS_DIR}/${SCENE}.yaml
data:
  output: ./output_phase9_canon_offline/${SCENE}
EOF
    cat > "$LIB/sbatch_phase9/${DS_TAG}_${SCENE}_overnight.sbatch" <<EOF
#!/bin/bash
#SBATCH --job-name=p9_${DS_TAG}_${SCENE}
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:30:00
#SBATCH --output=$LIB/logs/P9_${DS_TAG}_${SCENE}_%j.out
#SBATCH --error=$LIB/logs/P9_${DS_TAG}_${SCENE}_%j.err
set -eo pipefail

# ---- Stage A: canonical Unblur-SLAM online ----
cd $CANON
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam
export MKL_INTERFACE_LAYER="\${MKL_INTERFACE_LAYER:-LP64}"
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam
export LD_LIBRARY_PATH="\$_ENV/lib/python3.10/site-packages/open3d:\$_ENV/lib:\${LD_LIBRARY_PATH:-}"
export TRANSFORMERS_CACHE="\${TRANSFORMERS_CACHE:-$CANON/.cache/transformers}"
export HF_HOME="\${HF_HOME:-$CANON/.cache/huggingface}"
mkdir -p "\$TRANSFORMERS_CACHE" "\$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export UNBLUR_SKIP_NR_IQA=1

export BAGS_CKPT_SAVE=$CKPT
export BAGS_EVAL_BEFORE_REFINE=1
export BAGS_SKIP_REFINE=1

echo "[\$(date)] === STAGE A canonical online ${DS_TAG}/${SCENE} ==="
python run.py "configs/${DS_DIR}/${SCENE}_phase9.yaml"
test -f "\$BAGS_CKPT_SAVE" || { echo "[FATAL] ckpt missing: \$BAGS_CKPT_SAVE"; exit 1; }
ls -lh "\$BAGS_CKPT_SAVE"

# ---- Stage B: libA-AA canonical-BAGS offline refine ----
cd $LIB
conda deactivate
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export LD_LIBRARY_PATH="\$_ENV/lib/python3.10/site-packages/open3d:\$_ENV/lib:\${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export CUDA_LAUNCH_BLOCKING=1
export KERLR=5e-4
export UNBLUR_RENDERER_REVERT=1
export UNBLUR_AA_MIN_PX=0

# Symlink mono_priors from canonical-online output dir
SRC_DIR=\$(find $CANON/output_phase9_canon_online/${SCENE} -maxdepth 2 -type d -name "mono_priors" 2>/dev/null | head -1 | xargs dirname)
if [ -z "\$SRC_DIR" ]; then echo "[FATAL] can't find canonical mono_priors"; exit 1; fi
DST_PARENT=$LIB/output_phase9_canon_offline/${SCENE}
DST="\$DST_PARENT/\$(basename "\$SRC_DIR")"
rm -rf "\$DST_PARENT"
mkdir -p "\$DST"
ln -sfn "\$(realpath "\$SRC_DIR/mono_priors")" "\$DST/mono_priors"

echo "[\$(date)] === STAGE B canon-BAGS offline ${DS_TAG}/${SCENE} ==="
python run_bags_native_offline.py \\
    "configs_phase9/${DS_TAG}_${SCENE}_canon.yaml" \\
    "\$BAGS_CKPT_SAVE" --iters 26000 --densify_until 15000 --opacity_reset_interval 3000 \\
    --lr_scale 1.0 --use_blur_kernel

echo "[\$(date)] === DONE ${DS_TAG}/${SCENE} ==="
EOF
    sbatch "$LIB/sbatch_phase9/${DS_TAG}_${SCENE}_overnight.sbatch"
}

# motion: 10 scenes, skip blurbasket (already in flight)
for s in blurball blurbuick blurcoffee blurdecoration blurgirl blurheron blurparterre blurpuppet blurstair; do
    submit_scene motion "$s"
done
# defocus: 11 scenes
for s in defocusbush defocuscake defocuscaps defocuscisco defocuscoral defocuscupcake defocuscups defocusdaisy defocussausage defocusseal defocustools; do
    submit_scene defocus "$s"
done
echo "[done] queued 9 motion + 11 defocus = 20 Phase 9 overnight sbatches"

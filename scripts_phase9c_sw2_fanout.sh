#!/bin/bash
# Phase 9c sw=2 motion fan-out: canonical refine replay with paper-faithful
# sharp_loss_weight_value=2.0 override on motion scenes only.
# - Reuses Phase 9 Stage A before_refine ckpts (sw=10 online, but ckpt is just
#   3DGS+camera+optimizer state; the sw value gets reread at refine time).
# - Writes to a SEPARATE output dir so the prior sw=10 fanout artifacts (if any)
#   are preserved and the new sw=2 numbers are unambiguous.
# - Symlinks mono_priors from Phase 9 Stage A output so load_mono_depth works.
set -eo pipefail
CANON=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
LIB=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
mkdir -p $CANON/output_phase9c_canon_refine_sw2

submit() {
    local SCENE="$1"
    local CKPT=$CANON/output_phase9_canon_online/${SCENE}_before_refine.pt
    if [ ! -f "$CKPT" ]; then echo "[skip] no ckpt for $SCENE"; return; fi

    cat > "$CANON/configs/deblur_nerf_motion/${SCENE}_phase9c_sw2.yaml" <<EOF
inherit_from: ./configs/deblur_nerf_motion/${SCENE}.yaml
data:
  output: ./output_phase9c_canon_refine_sw2/${SCENE}
sharp_loss_weight_value: 2.0
EOF

    cat > "$LIB/sbatch_phase9/canon_refine_motion_${SCENE}_sw2.sbatch" <<EOF
#!/bin/bash
#SBATCH --job-name=p9c_sw2_${SCENE}
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=$LIB/logs/P9Csw2_motion_${SCENE}_%j.out
#SBATCH --error=$LIB/logs/P9Csw2_motion_${SCENE}_%j.err
set -eo pipefail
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

# Symlink mono_priors from Phase 9 Stage A output so load_mono_depth resolves.
SRC=\$(find $CANON/output_phase9_canon_online/${SCENE} -maxdepth 3 -type d -name "mono_priors" 2>/dev/null | head -1)
DST_PARENT=$CANON/output_phase9c_canon_refine_sw2/${SCENE}/${SCENE}
mkdir -p "\$DST_PARENT"
if [ -n "\$SRC" ] && [ ! -e "\$DST_PARENT/mono_priors" ]; then
    ln -sfn "\$(realpath "\$SRC")" "\$DST_PARENT/mono_priors"
fi

CKPT=$CKPT
CFG=configs/deblur_nerf_motion/${SCENE}_phase9c_sw2.yaml
echo "[\$(date)] === Phase 9c sw=2 motion ${SCENE} ==="
python replay_refine_phase9c.py "\$CFG" "\$CKPT"
echo "[\$(date)] === DONE ${SCENE} ==="
EOF
    sbatch "$LIB/sbatch_phase9/canon_refine_motion_${SCENE}_sw2.sbatch"
}

for s in blurball blurbasket blurbuick blurcoffee blurdecoration blurgirl blurheron blurparterre blurpuppet blurstair; do
    submit "$s"
done
echo "[done] queued 10 motion sw=2 Phase 9c replays"

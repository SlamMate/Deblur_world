#!/bin/bash
# Phase 9c fan-out: canonical Unblur-SLAM final_refine replayed from each
# Phase 9 Stage A before_refine ckpt. One sbatch per scene; 2-slot queue
# serializes them naturally. Skips blurball (the sanity job).
set -eo pipefail
CANON=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
LIB=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA

submit() {
    local DS_TAG="$1"   # motion|defocus
    local SCENE="$2"
    local CKPT=$CANON/output_phase9_canon_online/${SCENE}_before_refine.pt
    if [ ! -f "$CKPT" ]; then
        echo "[skip] no ckpt for $SCENE"
        return
    fi
    cat > "$LIB/sbatch_phase9/canon_refine_${DS_TAG}_${SCENE}.sbatch" <<EOF
#!/bin/bash
#SBATCH --job-name=p9c_${DS_TAG}_${SCENE}
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=$LIB/logs/P9C_${DS_TAG}_${SCENE}_%j.out
#SBATCH --error=$LIB/logs/P9C_${DS_TAG}_${SCENE}_%j.err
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

CKPT=$CKPT
CFG=configs/deblur_nerf_${DS_TAG}/${SCENE}_phase9.yaml
echo "[\$(date)] === Phase 9c ${DS_TAG}/${SCENE} ==="
python replay_refine_phase9c.py "\$CFG" "\$CKPT"
echo "[\$(date)] === DONE ${SCENE} ==="
EOF
    sbatch "$LIB/sbatch_phase9/canon_refine_${DS_TAG}_${SCENE}.sbatch"
}

for s in blurbasket blurbuick blurcoffee blurdecoration blurgirl blurheron blurparterre blurpuppet blurstair; do
    submit motion "$s"
done
for s in defocusbush defocuscake defocuscaps defocuscisco defocuscoral defocuscupcake defocuscups defocussausage defocusseal defocustools; do
    submit defocus "$s"
done
echo "[done] queued 9 motion + 10 defocus = 19 Phase 9c replay sbatches"

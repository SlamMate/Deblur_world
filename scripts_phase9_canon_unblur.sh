#!/bin/bash
# Phase 9: run canonical SlamMate/Unblur-SLAM online (paper-faithful "Ours
# w/o ref."), save before_refine ckpt, then refine it with canonical BAGS
# offline (Phase 7e recipe: lr=1.0, BPN, multi-scale kernel+res ramp).
#
# Canonical tree: /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM  (env: splat-slam)
# Offline driver: /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA  (env: splat-slam1)
#
# Smoke scope: blurbasket only (most prior data; Phase 7e from libA-AA ckpt
# gave 31.065 sharp PSNR — see how much higher we get from a paper-faithful
# starting ckpt).
set -eo pipefail

CANON=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
LIB=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
mkdir -p $LIB/logs $LIB/sbatch_phase9 $CANON/output_phase9_canon_online $LIB/output_phase9_canon_offline

submit_scene() {
    local SCENE="$1"
    local BASE="configs/deblur_nerf_motion/${SCENE}.yaml"
    local CKPT="$CANON/output_phase9_canon_online/${SCENE}_before_refine.pt"

    # canonical online config (override output dir).
    # NOTE: glorie_slam config loader resolves inherit_from relative to CWD,
    # not relative to the YAML file. Canonical CWD is the canonical tree root,
    # so use full repo-relative path.
    cat > "$CANON/configs/deblur_nerf_motion/${SCENE}_phase9_canon.yaml" <<EOF
inherit_from: ./configs/deblur_nerf_motion/${SCENE}.yaml
data:
  output: ./output_phase9_canon_online/${SCENE}
EOF
    # offline canon-BAGS config (libA-AA tree, CWD=$LIB)
    cat > "$LIB/configs_phase9/motion_${SCENE}_canon.yaml" <<EOF
inherit_from: ./configs/deblur_nerf_motion/${SCENE}.yaml
data:
  output: ./output_phase9_canon_offline/${SCENE}
EOF
    cat > "$LIB/sbatch_phase9/motion_${SCENE}_phase9.sbatch" <<EOF
#!/bin/bash
#SBATCH --job-name=p9_${SCENE}
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=$LIB/logs/P9_${SCENE}_%j.out
#SBATCH --error=$LIB/logs/P9_${SCENE}_%j.err
set -eo pipefail

# ---- Stage A: canonical Unblur-SLAM online + ckpt + before_refine eval ----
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

# Phase 9 knobs: save ckpt, evaluate before_refine, skip canonical's own refine
# (we want canon-BAGS offline to do the refine instead, in Stage B).
export BAGS_CKPT_SAVE=$CKPT
export BAGS_EVAL_BEFORE_REFINE=1
export BAGS_SKIP_REFINE=1

echo "[\$(date)] === STAGE A: canonical Unblur-SLAM online (${SCENE}) ==="
python run.py "configs/deblur_nerf_motion/${SCENE}_phase9_canon.yaml"

test -f "\$BAGS_CKPT_SAVE" || { echo "[FATAL] ckpt missing: \$BAGS_CKPT_SAVE"; exit 1; }
ls -lh "\$BAGS_CKPT_SAVE"

# ---- Stage B: libA-AA canonical-BAGS offline refine on the canonical ckpt ----
cd $LIB
conda deactivate
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export LD_LIBRARY_PATH="\$_ENV/lib/python3.10/site-packages/open3d:\$_ENV/lib:\${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export CUDA_LAUNCH_BLOCKING=1
export KERLR=5e-4
# Link the mono_priors from canonical-online output so the offline driver can
# find them.
SRC_DIR=\$(find $CANON/output_phase9_canon_online/${SCENE} -maxdepth 2 -type d -name "mono_priors" 2>/dev/null | head -1 | xargs dirname)
DST_PARENT=$LIB/output_phase9_canon_offline/${SCENE}
DST="\$DST_PARENT/\$(basename "\$SRC_DIR")"
rm -rf "\$DST_PARENT"
mkdir -p "\$DST"
ln -sfn "\$(realpath "\$SRC_DIR/mono_priors")" "\$DST/mono_priors"

echo "[\$(date)] === STAGE B: canonical BAGS offline refine on canonical ckpt ==="
python run_bags_native_offline.py \\
    "configs_phase9/motion_${SCENE}_canon.yaml" \\
    "\$BAGS_CKPT_SAVE" --iters 26000 --densify_until 15000 --opacity_reset_interval 3000 \\
    --lr_scale 1.0 --use_blur_kernel

echo "[\$(date)] === RESULTS ${SCENE} ==="
python <<'PYEOF'
import json, os
def br(p):
    if not os.path.exists(p): return {}
    try: return json.load(open(p))
    except Exception: return {}
def f(x,n=3): return f"{x:.{n}f}" if isinstance(x,(int,float)) else "  --  "
def f4(x):    return f"{x:.4f}"  if isinstance(x,(int,float)) else "  --  "

scene = "${SCENE}"
# Canonical online before_refine
br_d = br(f"$CANON/output_phase9_canon_online/{scene}/{scene}/psnr/before_refine/final_result.json")
# canon-BAGS-offline after_refine
ar_d = br(f"$LIB/output_phase9_canon_offline/{scene}/{scene}/psnr/after_refine/final_result.json")

print(f"  scene = {scene}")
print(f"  paper Ours-w/o-ref. = 28.22 / 0.1053")
print(f"  paper Ours-full    = 29.49 / 0.0728")
print()
print(f"  canonical online (Stage A) before_refine sharp_psnr={f(br_d.get('mean_psnr_sharp_frames_only'))}  lpips={f4(br_d.get('mean_lpips_sharp_frames_only'))}  all_psnr={f(br_d.get('mean_psnr'))}")
print(f"  canon-BAGS offline (Stage B) after_refine sharp_psnr={f(ar_d.get('mean_psnr_sharp_frames_only'))}  lpips={f4(ar_d.get('mean_lpips_sharp_frames_only'))}  all_psnr={f(ar_d.get('mean_psnr'))}")
print()
# Comparisons against prior runs of canon-BAGS-from-libA-AA-ckpt (Phase 7e)
prior_libA_ckpt = br(f"$LIB/output_bags_native_canon/{scene}/{scene}/psnr/after_refine/final_result.json")
if prior_libA_ckpt:
    print(f"  prior canon-BAGS offline from libA-AA ckpt (Phase 7e): sharp_psnr={f(prior_libA_ckpt.get('mean_psnr_sharp_frames_only'))}  lpips={f4(prior_libA_ckpt.get('mean_lpips_sharp_frames_only'))}")
PYEOF
EOF
    sbatch "$LIB/sbatch_phase9/motion_${SCENE}_phase9.sbatch"
}

mkdir -p $LIB/configs_phase9
submit_scene blurbasket
echo "[done] queued canonical-online + canon-BAGS-refine for blurbasket"

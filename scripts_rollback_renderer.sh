#!/bin/bash
# Rollback A/B #2 (Phase 8b): revert the renderer Mip-Splatting integration
# as a SET via UNBLUR_RENDERER_REVERT=1 + UNBLUR_AA_MIN_PX=0.
#   antialiasing=True -> False
#   get_opacity_with_3D_filter -> get_opacity
#   get_scaling_with_3D_filter -> get_scaling
#   _screen_space_scale_floor disabled (UNBLUR_AA_MIN_PX=0)
# Same 3 motion scenes as Phase 8a (blurgirl/blurbasket/blurparterre) for
# direct apples-to-apples comparison.
# Outputs to output_rollback_renderer/ so other trees stay untouched.
set -eo pipefail
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
mkdir -p logs sbatch_rollback configs_rollback output_rollback_renderer

submit_scene() {
    local SCENE="$1"
    local BASE="configs/deblur_nerf_motion/${SCENE}.yaml"
    cat > "configs_rollback/motion_${SCENE}_rendrev.yaml" <<EOF
inherit_from: ./${BASE}
data:
  output: ./output_rollback_renderer/motion_${SCENE}_online
EOF
    cat > "sbatch_rollback/motion_${SCENE}_rendrev.sbatch" <<EOF
#!/bin/bash
#SBATCH --job-name=rb_rend_${SCENE}
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/RB_rend_${SCENE}_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/RB_rend_${SCENE}_%j.err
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
# THE rollback knobs — disables the libA-AA renderer Mip-Splatting integration
# as a set: antialiasing=False, opacity/scaling without 3D filter, and the
# UNBLUR_AA_MIN_PX scale floor (kept at 0).
export UNBLUR_RENDERER_REVERT=1
export UNBLUR_AA_MIN_PX=0

echo "[\$(date)] === ROLLBACK renderer-revert motion/${SCENE} ==="
python run.py "configs_rollback/motion_${SCENE}_rendrev.yaml"

echo "[\$(date)] === RESULT motion/${SCENE} (rendrev) vs baselines ==="
python <<'PYEOF'
import json, os, glob

def br(p):
    if not os.path.exists(p): return {}
    try: return json.load(open(p))
    except Exception: return {}
def f(x,n=3): return f"{x:.{n}f}" if isinstance(x,(int,float)) else "  -- "
def f4(x): return f"{x:.4f}" if isinstance(x,(int,float)) else "  --  "

scene = "${SCENE}"
F3DON_PATHS = {
    "blurgirl":     "output_ckpt_smoke_AB/normal_blurgirl/blurgirl/psnr",
    "blurbasket":   "output_ckpt_smoke_AB/normal/blurbasket/psnr",
    "blurparterre": "output_overnight/motion_blurparterre_online/blurparterre/psnr",
}
F3DOFF = f"output_rollback_f3doff/motion_{scene}_online/{scene}/psnr"
RENDREV = f"output_rollback_renderer/motion_{scene}_online/{scene}/psnr"

print(f"  scene = {scene}")
print(f"  paper Ours-w/o-ref. = 28.22 / 0.1053  (before_refine sharp)")
print(f"  paper Ours-full    = 29.49 / 0.0728  (after_refine sharp)")
print(f"  {'variant':>10s} | {'before psnr':>11s} {'lpips':>7s} | {'after psnr':>10s} {'lpips':>7s}")
for tag, root in (("f3don", F3DON_PATHS[scene]), ("f3doff", F3DOFF), ("rendrev", RENDREV)):
    bd = br(os.path.join(root, "before_refine", "final_result.json"))
    ad = br(os.path.join(root, "after_refine",  "final_result.json"))
    bp, bl = bd.get("mean_psnr_sharp_frames_only"), bd.get("mean_lpips_sharp_frames_only")
    ap, al = ad.get("mean_psnr_sharp_frames_only"), ad.get("mean_lpips_sharp_frames_only")
    print(f"  {tag:>10s} | {f(bp):>11s} {f4(bl):>7s} | {f(ap):>10s} {f4(al):>7s}")
PYEOF
EOF
    sbatch "sbatch_rollback/motion_${SCENE}_rendrev.sbatch"
}

for s in blurgirl blurbasket blurparterre; do
    submit_scene "$s"
done
echo "[done] queued 3 renderer-rollback sbatches."

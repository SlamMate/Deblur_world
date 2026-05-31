#!/usr/bin/env python3
"""Phase 11d: blur-kernel LR sensitivity sweep on the R1 champion recipe.
BAGS_KERNEL_LR_SCALE multiplies the MLP (blur-kernel) LR in final_refine
(effective = mlp_base_lr * lr_mult * scale). Baseline scale=1.0 == R1 (reuse
phase11c/phase11). Scenes: blurbasket (motion) + defocuscups (defocus).
Replay-only. Output: output_phase11d/.
"""
import os, stat

ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
SBDIR = f"{ROOT}/sbatch_phase11d"; CFGDIR = f"{ROOT}/configs_phase11d"
for d in (SBDIR, CFGDIR, f"{ROOT}/logs_phase11d"):
    os.makedirs(d, exist_ok=True)

SCENES = {  # tag -> (scene, base_dir)
    "motion_blurbasket":   ("blurbasket",  "configs/deblur_nerf_motion"),
    "defocus_defocuscups": ("defocuscups", "configs/deblur_nerf_defocus"),
}
SCALES = {"K01": "0.1", "K03": "0.3", "K3": "3.0", "K10": "10.0"}  # 1.0==R1 baseline

CFG = """inherit_from: ./{base}/{scene}.yaml
data:
  output: {ROOT}/output_phase11d/{lab}/{tag}
sharp_loss_weight_value: 2.0
"""
TEMPLATE = """#!/bin/bash
#SBATCH --job-name=p11d_{lab}_{tag}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={ROOT}/logs_phase11d/p11d_{lab}_{tag}_%j.out
#SBATCH --error={ROOT}/logs_phase11d/p11d_{lab}_{tag}_%j.err
set -eo pipefail
cd {ROOT}
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export MKL_INTERFACE_LAYER="${{MKL_INTERFACE_LAYER:-LP64}}"
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export LD_LIBRARY_PATH="$_ENV/lib/python3.10/site-packages/open3d:$_ENV/lib:${{LD_LIBRARY_PATH:-}}"
export TRANSFORMERS_CACHE="${{TRANSFORMERS_CACHE:-{ROOT}/.cache/transformers}}"
export HF_HOME="${{HF_HOME:-{ROOT}/.cache/huggingface}}"
mkdir -p "$TRANSFORMERS_CACHE" "$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export UNBLUR_SKIP_NR_IQA=1
export BAGS_REFINE_LOSS_REVERT=1
export BAGS_REFINE_DENSIFY=0
export BAGS_REFINE_FILTER_3D=none
export UNBLUR_RENDERER_REVERT=1
export UNBLUR_AA_MIN_PX=0
export BAGS_KERNEL_LR_SCALE={scale}
CKPT="{ROOT}/ckpts_phase10d/{tag}_C0.pt"
if [ ! -f "$CKPT" ]; then echo "[ERROR] missing ckpt $CKPT"; exit 1; fi
REPLAY_SCENE="{ROOT}/output_phase11d/{lab}/{tag}/{scene}"
ONLINE_SCENE="{ROOT}/output_phase10d/C0/{tag}/{scene}"
mkdir -p "$REPLAY_SCENE"
if [ -d "$ONLINE_SCENE/mono_priors" ]; then
  ln -sfn "$ONLINE_SCENE/mono_priors" "$REPLAY_SCENE/mono_priors"
else
  echo "[ERROR] missing online mono_priors: $ONLINE_SCENE/mono_priors"; exit 1
fi
echo "[$(date)] === Phase 11d kernel_lr_scale={scale} {tag} ==="
python -u replay_refine.py "configs_phase11d/{lab}_{tag}.yaml" "$CKPT"
echo "[$(date)] === RESULT {lab} {tag} ==="
python <<PYEOF
import json, os
p="$REPLAY_SCENE/psnr/after_refine/final_result.json"
r=json.load(open(p)) if os.path.exists(p) else {{}}
print(f"  scale={scale} {tag} sharp={{r.get('mean_psnr_sharp','--')}} lpips={{r.get('mean_lpips_sharp','--')}}")
PYEOF
"""

submit = ["#!/bin/bash", "set -e", f"cd {ROOT}"]
for tag, (scene, base) in SCENES.items():
    for lab, scale in SCALES.items():
        open(f"{CFGDIR}/{lab}_{tag}.yaml", "w").write(
            CFG.format(base=base, scene=scene, ROOT=ROOT, lab=lab, tag=tag))
        path = f"{SBDIR}/p11d_{lab}_{tag}.sbatch"
        open(path, "w").write(TEMPLATE.format(
            ROOT=ROOT, lab=lab, tag=tag, scene=scene, scale=scale))
        submit.append(f"sbatch {path}")
sp = f"{ROOT}/scripts_phase11d_submit.sh"
open(sp, "w").write("\n".join(submit) + "\n")
os.chmod(sp, os.stat(sp).st_mode | stat.S_IEXEC | stat.S_IXGRP)
print(f"generated {len(SCENES)*len(SCALES)} jobs; submit: {sp}")

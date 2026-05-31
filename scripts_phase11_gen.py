#!/usr/bin/env python3
"""Phase 11 A/B: direct multi-resolution rendering in final_refine.

Replays the SAME C0 online checkpoint through final_refine under two refine
recipes, isolating the rendering change:
  R1  = current best (full-res render + image downsample; Mip off in refine).
  DMR = R1 + BAGS_DIRECT_MULTIRES=1 (rasterize directly at the BPN scale 4->2->1,
        per-scale 3D-filter refresh, Mip on) -- the original-BAGS regime.

R1 here is a fresh re-run of the proven recipe; with DMR off the edited code
path is a no-op, so it also regression-checks that output_phase10e/R1 reproduces.
Writes to output_phase11_directmr/ (NOT the BAGS-SLAM output_* symlinks).
"""
import os, stat

ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
SBDIR = f"{ROOT}/sbatch_phase11"
os.makedirs(SBDIR, exist_ok=True)
os.makedirs(f"{ROOT}/logs_phase11", exist_ok=True)

SCENES = {
    "motion_blurbasket":   ("blurbasket",  "motion_blurbasket"),
    "defocus_defocuscups": ("defocuscups", "defocus_defocuscups"),
}
# arm -> extra env lines
ARMS = {
    "R1":  [],
    "DMR": ["export BAGS_DIRECT_MULTIRES=1"],
}

TEMPLATE = """#!/bin/bash
#SBATCH --job-name=p11_{arm}_{tag}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={ROOT}/logs_phase11/p11_{arm}_{tag}_%j.out
#SBATCH --error={ROOT}/logs_phase11/p11_{arm}_{tag}_%j.err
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
{extra_env}
CKPT="{ROOT}/ckpts_phase10d/{tag}_C0.pt"
if [ ! -f "$CKPT" ]; then echo "[ERROR] missing ckpt $CKPT"; exit 1; fi
REPLAY_SCENE="{ROOT}/output_phase11_directmr/{arm}/{tag}/{scene}"
ONLINE_SCENE="{ROOT}/output_phase10d/C0/{tag}/{scene}"
mkdir -p "$REPLAY_SCENE"
if [ -d "$ONLINE_SCENE/mono_priors" ]; then
  ln -sfn "$ONLINE_SCENE/mono_priors" "$REPLAY_SCENE/mono_priors"
else
  echo "[ERROR] missing online mono_priors: $ONLINE_SCENE/mono_priors"; exit 1
fi
echo "[$(date)] === Phase 11 {arm} direct-multires-refine {tag} ==="
python -u replay_refine.py "configs_phase11/{arm}_{tag}.yaml" "$CKPT"
echo "[$(date)] === RESULT {arm} {tag} ==="
python <<PYEOF
import json, os
p="$REPLAY_SCENE/psnr/after_refine/final_result.json"
r=json.load(open(p)) if os.path.exists(p) else {{}}
print(f"  {arm} {tag} after sharp_frames_only={{r.get('mean_psnr_sharp_frames_only','--')}} mean_sharp={{r.get('mean_psnr_sharp','--')}}")
PYEOF
"""

submit = ["#!/bin/bash", "set -e", f"cd {ROOT}"]
for tag, (scene, _) in SCENES.items():
    for arm, extra in ARMS.items():
        body = TEMPLATE.format(
            ROOT=ROOT, arm=arm, tag=tag, scene=scene,
            extra_env="\n".join(extra),
        )
        path = f"{SBDIR}/p11_{arm}_{tag}.sbatch"
        with open(path, "w") as f:
            f.write(body)
        submit.append(f"sbatch {path}")
        print("wrote", path)

sp = f"{ROOT}/scripts_phase11_submit.sh"
with open(sp, "w") as f:
    f.write("\n".join(submit) + "\n")
os.chmod(sp, os.stat(sp).st_mode | stat.S_IEXEC | stat.S_IXGRP)
print("wrote", sp)

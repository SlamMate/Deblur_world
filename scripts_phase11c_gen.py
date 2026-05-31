#!/usr/bin/env python3
"""Phase 11c: apply DMR to ALL replay-able Deblur-NeRF scenes (6: 3 motion + 3
defocus, the scenes with C0 online ckpts). Arms: R1 (no Mip), DMRfull (Mip on all
scales + consistent eval), DMRpolish (Mip on low-res scales only + sharp polish).
R1 for blurbasket/defocuscups is reused from output_phase11_directmr (skipped here).
Replay-only (replay_refine.py + ckpts_phase10d/<tag>_C0.pt). Output: output_phase11c/.
"""
import os, stat

ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
SBDIR = f"{ROOT}/sbatch_phase11c"; CFGDIR = f"{ROOT}/configs_phase11c"
for d in (SBDIR, CFGDIR, f"{ROOT}/logs_phase11c"):
    os.makedirs(d, exist_ok=True)

# tag -> (scene, modality)
SCENES = {
    "motion_blurbasket":   ("blurbasket",     "motion"),
    "motion_blurgirl":     ("blurgirl",       "motion"),
    "motion_blurparterre": ("blurparterre",   "motion"),
    "defocus_defocuscups": ("defocuscups",    "defocus"),
    "defocus_defocussausage": ("defocussausage", "defocus"),
    "defocus_defocusseal": ("defocusseal",    "defocus"),
}
ARMS = {
    "R1":        [],
    "DMRfull":   ["export BAGS_DIRECT_MULTIRES=1", "export BAGS_EVAL_MIP=1"],
    "DMRpolish": ["export BAGS_DIRECT_MULTIRES=1", "export BAGS_DMR_SCALE1_MIP=0"],
}
# R1 already done in phase11 for these tags -> reuse, don't re-run.
SKIP = {("R1", "motion_blurbasket"), ("R1", "defocus_defocuscups")}

BASE = {"motion": "configs/deblur_nerf_motion", "defocus": "configs/deblur_nerf_defocus"}

CFG = """inherit_from: ./{base}/{scene}.yaml
data:
  output: {ROOT}/output_phase11c/{arm}/{tag}
sharp_loss_weight_value: 2.0
"""

TEMPLATE = """#!/bin/bash
#SBATCH --job-name=p11c_{arm}_{tag}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={ROOT}/logs_phase11c/p11c_{arm}_{tag}_%j.out
#SBATCH --error={ROOT}/logs_phase11c/p11c_{arm}_{tag}_%j.err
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
REPLAY_SCENE="{ROOT}/output_phase11c/{arm}/{tag}/{scene}"
ONLINE_SCENE="{ROOT}/output_phase10d/C0/{tag}/{scene}"
mkdir -p "$REPLAY_SCENE"
if [ -d "$ONLINE_SCENE/mono_priors" ]; then
  ln -sfn "$ONLINE_SCENE/mono_priors" "$REPLAY_SCENE/mono_priors"
else
  echo "[ERROR] missing online mono_priors: $ONLINE_SCENE/mono_priors"; exit 1
fi
echo "[$(date)] === Phase 11c {arm} {tag} ==="
python -u replay_refine.py "configs_phase11c/{arm}_{tag}.yaml" "$CKPT"
echo "[$(date)] === RESULT {arm} {tag} ==="
python <<PYEOF
import json, os
p="$REPLAY_SCENE/psnr/after_refine/final_result.json"
r=json.load(open(p)) if os.path.exists(p) else {{}}
print(f"  {arm} {tag} sharp={{r.get('mean_psnr_sharp','--')}} lpips={{r.get('mean_lpips_sharp','--')}}")
PYEOF
"""

submit = ["#!/bin/bash", "set -e", f"cd {ROOT}"]
n = 0
for tag, (scene, mod) in SCENES.items():
    for arm, extra in ARMS.items():
        if (arm, tag) in SKIP:
            continue
        open(f"{CFGDIR}/{arm}_{tag}.yaml", "w").write(
            CFG.format(base=BASE[mod], scene=scene, ROOT=ROOT, arm=arm, tag=tag))
        path = f"{SBDIR}/p11c_{arm}_{tag}.sbatch"
        open(path, "w").write(TEMPLATE.format(
            ROOT=ROOT, arm=arm, tag=tag, scene=scene, extra_env="\n".join(extra)))
        submit.append(f"sbatch {path}")
        n += 1
sp = f"{ROOT}/scripts_phase11c_submit.sh"
open(sp, "w").write("\n".join(submit) + "\n")
os.chmod(sp, os.stat(sp).st_mode | stat.S_IEXEC | stat.S_IXGRP)
print(f"generated {n} jobs (configs in configs_phase11c/, sbatch in sbatch_phase11c/)")
print("submit script:", sp)

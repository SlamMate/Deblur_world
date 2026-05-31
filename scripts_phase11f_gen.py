#!/usr/bin/env python3
"""Phase 11f: FULL-pipeline (online+offline) test of direct-multi-res, to isolate
the ONLINE contribution. Runs run.py from scratch (online tracking+mapping ->
final_refine -> eval), unlike the replay-only Phase 11a-d.

Two internally-consistent arms (Mip throughout vs Mip nowhere):
  CANON   = canonical online + R1 refine + eval Mip-off  (== R1 baseline 26.50/27.84).
  FULLdmr = online DMR (BAGS_DIRECT_MULTIRES_ONLINE) + offline DMRfull
            (BAGS_DIRECT_MULTIRES) + eval Mip-on (BAGS_EVAL_MIP), Mip on end-to-end.
Combined with Phase 11 (offline-only DMR ~= canon), FULLdmr - CANON isolates the
online contribution. Scenes: blurbasket (motion) + defocuscups (defocus).
Output: output_phase11e/. Entirely within BAGS-SLAM-libA-AA.
"""
import os, stat

ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
SBDIR = f"{ROOT}/sbatch_phase11e"; CFGDIR = f"{ROOT}/configs_phase11e"
for d in (SBDIR, CFGDIR, f"{ROOT}/logs_phase11e"):
    os.makedirs(d, exist_ok=True)

SCENES = {  # tag -> (scene, base_dir)
    "motion_blurgirl":       ("blurgirl",       "configs/deblur_nerf_motion"),
    "motion_blurparterre":   ("blurparterre",   "configs/deblur_nerf_motion"),
    "defocus_defocussausage":("defocussausage", "configs/deblur_nerf_defocus"),
    "defocus_defocusseal":   ("defocusseal",    "configs/deblur_nerf_defocus"),
}
ARMS = {
    "CANON":   [],
    "FULLdmr": ["export BAGS_DIRECT_MULTIRES_ONLINE=1",
                "export BAGS_DIRECT_MULTIRES=1",
                "export BAGS_EVAL_MIP=1",
                "export BAGS_ONLINE_FILTER_3D=0"],  # DMR helper manages filter_3D
}

CFG = """inherit_from: ./{base}/{scene}.yaml
data:
  output: {ROOT}/output_phase11e/{arm}/{tag}
sharp_loss_weight_value: 2.0
"""
TEMPLATE = """#!/bin/bash
#SBATCH --job-name=p11e_{arm}_{tag}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={ROOT}/logs_phase11e/p11e_{arm}_{tag}_%j.out
#SBATCH --error={ROOT}/logs_phase11e/p11e_{arm}_{tag}_%j.err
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
echo "[$(date)] === Phase 11f {arm} {tag} (FULL run.py online+offline) ==="
python -u run.py "configs_phase11e/{arm}_{tag}.yaml"
echo "[$(date)] === RESULT {arm} {tag} ==="
python <<PYEOF
import json, os
base="{ROOT}/output_phase11e/{arm}/{tag}/{scene}"
for stage in ("before_refine","after_refine"):
    p=os.path.join(base,"psnr",stage,"final_result.json")
    r=json.load(open(p)) if os.path.exists(p) else {{}}
    print("  {arm} {tag} "+stage+": sharp=%s lpips=%s"%(r.get("mean_psnr_sharp","--"), r.get("mean_lpips_sharp","--")))
PYEOF
"""

submit = ["#!/bin/bash", "set -e", f"cd {ROOT}"]
for tag, (scene, base) in SCENES.items():
    for arm, extra in ARMS.items():
        open(f"{CFGDIR}/{arm}_{tag}.yaml", "w").write(
            CFG.format(base=base, scene=scene, ROOT=ROOT, arm=arm, tag=tag))
        path = f"{SBDIR}/p11e_{arm}_{tag}.sbatch"
        open(path, "w").write(TEMPLATE.format(
            ROOT=ROOT, arm=arm, tag=tag, scene=scene, extra_env="\n".join(extra)))
        submit.append(f"sbatch {path}")
sp = f"{ROOT}/scripts_phase11f_submit.sh"
open(sp, "w").write("\n".join(submit) + "\n")
os.chmod(sp, os.stat(sp).st_mode | stat.S_IEXEC | stat.S_IXGRP)
print(f"generated {len(SCENES)*len(ARMS)} full-pipeline jobs; submit: {sp}")

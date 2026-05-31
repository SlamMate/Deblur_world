#!/usr/bin/env python3
"""Phase 11b: corrected direct-multi-res A/B with CONSISTENT train/eval Mip.

Phase 11a found DMR (Mip on in train, Mip OFF in eval) catastrophic (-7/-11 dB)
due to a train/eval Mip mismatch (gaussians optimized under AA+3D-filter, rendered
without them -> hazy washed-out). Two principled, consistent variants:

  DMRfull   = Mip ON at all scales (4,2,1) + eval Mip ON  (faithful BAGS port).
  DMRpolish = Mip ON only at low-res scales (4,2); Mip OFF at full-res scale-1
              polish + eval Mip OFF (informed hybrid: Mip where it belongs, sharp
              polish + eval where we know Mip-off is best).

Same C0 ckpt replay; compare vs R1 (26.50 motion / 27.84 defocus).
"""
import os, stat

ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
SBDIR = f"{ROOT}/sbatch_phase11"
os.makedirs(SBDIR, exist_ok=True)
os.makedirs(f"{ROOT}/logs_phase11", exist_ok=True)

SCENES = {"motion_blurbasket": "blurbasket", "defocus_defocuscups": "defocuscups"}
ARMS = {
    "DMRfull":   ["export BAGS_DIRECT_MULTIRES=1", "export BAGS_EVAL_MIP=1"],
    "DMRpolish": ["export BAGS_DIRECT_MULTIRES=1", "export BAGS_DMR_SCALE1_MIP=0"],
}

TEMPLATE = """#!/bin/bash
#SBATCH --job-name=p11b_{arm}_{tag}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={ROOT}/logs_phase11/p11b_{arm}_{tag}_%j.out
#SBATCH --error={ROOT}/logs_phase11/p11b_{arm}_{tag}_%j.err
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
echo "[$(date)] === Phase 11b {arm} {tag} ==="
python -u replay_refine.py "configs_phase11/{arm}_{tag}.yaml" "$CKPT"
echo "[$(date)] === RESULT {arm} {tag} ==="
python <<PYEOF
import json, os
p="$REPLAY_SCENE/psnr/after_refine/final_result.json"
r=json.load(open(p)) if os.path.exists(p) else {{}}
print(f"  {arm} {tag} after sharp_frames={{r.get('mean_psnr_sharp_frames_only','--')}} mean_sharp={{r.get('mean_psnr_sharp','--')}}")
PYEOF
"""

submit = ["#!/bin/bash", "set -e", f"cd {ROOT}"]
for tag, scene in SCENES.items():
    for arm, extra in ARMS.items():
        body = TEMPLATE.format(ROOT=ROOT, arm=arm, tag=tag, scene=scene,
                               extra_env="\n".join(extra))
        path = f"{SBDIR}/p11b_{arm}_{tag}.sbatch"
        open(path, "w").write(body)
        submit.append(f"sbatch {path}")
        print("wrote", path)

sp = f"{ROOT}/scripts_phase11b_submit.sh"
open(sp, "w").write("\n".join(submit) + "\n")
os.chmod(sp, os.stat(sp).st_mode | stat.S_IEXEC | stat.S_IXGRP)
print("wrote", sp)

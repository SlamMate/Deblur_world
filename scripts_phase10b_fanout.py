"""Phase 10b fanout: 5-variant smart-Mip ablation × 6 scenes = 30 jobs.

Goal: BEAT canonical Unblur-SLAM (motion 29.39 dB / defocus 28.07 dB)
by using Mip-Splatting only where it helps multi-scale alignment,
not as a global always-on which Phase 8b proved hurts.

Variants (all set UNBLUR_RENDERER_REVERT=1 + BAGS_REFINE_DENSIFY=0
as the Phase 8b "Mip-off" baseline; smart-Mip env knobs flip Mip ON
inside specific windows):

  B0  baseline (Mip off everywhere)             — Phase 8b winner
  B1  + BAGS_MIP_RAMP=1                          (refine scale-3/2 only)
  B2  + BAGS_MIP_RAMP_ONLINE=1                   (online per-frame ramp too)
  B3  + BAGS_MIP_LAST_K=10                       (full smart Mip)
  B4    BAGS_MIP_LAST_K=10 only (no ramp)        (handoff tail only)
"""
import os

ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
CFG_DIR = f"{ROOT}/configs_phase10b"
SB_DIR  = f"{ROOT}/sbatch_phase10b"
LOG_DIR = f"{ROOT}/logs_phase10b"
OUT_ROOT = "./output_phase10b"

SCENES = {
    "motion":  ["blurbasket", "blurgirl", "blurparterre"],
    "defocus": ["defocuscups", "defocussausage", "defocusseal"],
}

# All variants pin the Phase 8b "Mip-off baseline" envs.
BASE_ENV = {
    "UNBLUR_RENDERER_REVERT": "1",
    "UNBLUR_AA_MIN_PX": "0",
    "BAGS_REFINE_DENSIFY": "0",
}

VARIANTS = [
    ("B0", {}),
    ("B1", {"BAGS_MIP_RAMP": "1"}),
    ("B2", {"BAGS_MIP_RAMP": "1", "BAGS_MIP_RAMP_ONLINE": "1"}),
    ("B3", {"BAGS_MIP_RAMP": "1", "BAGS_MIP_RAMP_ONLINE": "1",
            "BAGS_MIP_LAST_K": "10"}),
    ("B4", {"BAGS_MIP_LAST_K": "10"}),
]

DS_TO_BASEDIR = {"motion": "deblur_nerf_motion", "defocus": "deblur_nerf_defocus"}

SBATCH_TMPL = """#!/bin/bash
#SBATCH --job-name=p10b_{vname}_{scene}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={log_dir}/p10b_{vname}_{ds}_{scene}_%j.out
#SBATCH --error={log_dir}/p10b_{vname}_{ds}_{scene}_%j.err
set -eo pipefail
cd {root}
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export MKL_INTERFACE_LAYER="${{MKL_INTERFACE_LAYER:-LP64}}"
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export LD_LIBRARY_PATH="$_ENV/lib/python3.10/site-packages/open3d:$_ENV/lib:${{LD_LIBRARY_PATH:-}}"
export TRANSFORMERS_CACHE="${{TRANSFORMERS_CACHE:-{root}/.cache/transformers}}"
export HF_HOME="${{HF_HOME:-{root}/.cache/huggingface}}"
mkdir -p "$TRANSFORMERS_CACHE" "$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export UNBLUR_SKIP_NR_IQA=1
{env_block}
echo "[$(date)] === Phase 10b {vname} {ds}/{scene} ==="
python run.py "configs_phase10b/{ds}_{scene}_{vname}.yaml"

echo "[$(date)] === RESULT phase10b/{vname}/{ds}/{scene} ==="
python <<'PYEOF'
import json, os
def br(p):
    if not os.path.exists(p): return {{}}
    try: return json.load(open(p))
    except Exception: return {{}}
def f(x): return f"{{x:.3f}}" if isinstance(x,(int,float)) else "  --  "
def f4(x): return f"{{x:.4f}}" if isinstance(x,(int,float)) else "  --  "

scene = "{scene}"
v = "{vname}"
ds = "{ds}"
psnr_dir = f"./output_phase10b/{{v}}/{{ds}}_{{scene}}/{{scene}}/psnr"
bef = br(f"{{psnr_dir}}/before_refine/final_result.json")
aft = br(f"{{psnr_dir}}/after_refine/final_result.json")
print(f"  before sharp={{f(bef.get('mean_psnr_sharp_frames_only'))}} lpips={{f4(bef.get('mean_lpips_sharp_frames_only'))}}")
print(f"  after  sharp={{f(aft.get('mean_psnr_sharp_frames_only'))}} lpips={{f4(aft.get('mean_lpips_sharp_frames_only'))}}")
PYEOF
"""

CFG_TMPL = """inherit_from: ./configs/{base_dir}/{scene}.yaml
data:
  output: {out_root}/{vname}/{ds}_{scene}
"""

def main():
    os.makedirs(CFG_DIR, exist_ok=True)
    os.makedirs(SB_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    n_cfg = n_sb = 0
    for ds, scenes in SCENES.items():
        for scene in scenes:
            for vname, extra_env in VARIANTS:
                cfg_path = f"{CFG_DIR}/{ds}_{scene}_{vname}.yaml"
                with open(cfg_path, "w") as fh:
                    fh.write(CFG_TMPL.format(
                        base_dir=DS_TO_BASEDIR[ds], scene=scene,
                        out_root=OUT_ROOT, vname=vname, ds=ds,
                    ))
                n_cfg += 1
                env = {**BASE_ENV, **extra_env}
                env_lines = "\n".join(f"export {k}={v}" for k, v in env.items())
                sb_path = f"{SB_DIR}/{ds}_{scene}_{vname}.sbatch"
                with open(sb_path, "w") as fh:
                    fh.write(SBATCH_TMPL.format(
                        vname=vname, scene=scene, ds=ds, root=ROOT,
                        log_dir=LOG_DIR, env_block=env_lines,
                    ))
                os.chmod(sb_path, 0o755)
                n_sb += 1
    print(f"Generated {n_cfg} configs, {n_sb} sbatches.")
    submit = f"{ROOT}/scripts_phase10b_submit.sh"
    with open(submit, "w") as fh:
        fh.write("#!/bin/bash\nset -e\ncd " + ROOT + "\n")
        for ds, scenes in SCENES.items():
            for scene in scenes:
                for vname, _ in VARIANTS:
                    fh.write(f"sbatch sbatch_phase10b/{ds}_{scene}_{vname}.sbatch\n")
    os.chmod(submit, 0o755)
    print(f"Submit script: {submit}")

if __name__ == "__main__":
    main()

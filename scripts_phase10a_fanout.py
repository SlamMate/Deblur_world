"""Phase 10a fanout: generate 24 configs + 24 sbatches for the
revert-sequence ablation (A0/A1/A2/A3 × 6 scenes).

Variants (cumulative):
  A0  no flags                     (current libA-AA baseline)
  A1  RENDERER_REVERT=1 + REFINE_DENSIFY=0
  A2  A1 + REFINE_LOSS_REVERT=1
  A3  A2 + composite_blur:True (per-scene yaml override)

Scenes:
  motion : blurbasket, blurgirl, blurparterre  (Phase 8b set)
  defocus: defocuscups, defocussausage, defocusseal  (worst regressors)
"""
import os

ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
CFG_DIR = f"{ROOT}/configs_phase10a"
SB_DIR  = f"{ROOT}/sbatch_phase10a"
LOG_DIR = f"{ROOT}/logs_phase10a"
OUT_ROOT = "./output_phase10a"

SCENES = {
    "motion":  ["blurbasket", "blurgirl", "blurparterre"],
    "defocus": ["defocuscups", "defocussausage", "defocusseal"],
}

# (variant_name, env_overrides, composite_blur_override)
VARIANTS = [
    ("A0", {}, None),
    ("A1", {"UNBLUR_RENDERER_REVERT": "1", "BAGS_REFINE_DENSIFY": "0"}, None),
    ("A2", {"UNBLUR_RENDERER_REVERT": "1", "BAGS_REFINE_DENSIFY": "0",
            "BAGS_REFINE_LOSS_REVERT": "1"}, None),
    ("A3", {"UNBLUR_RENDERER_REVERT": "1", "BAGS_REFINE_DENSIFY": "0",
            "BAGS_REFINE_LOSS_REVERT": "1"}, True),
]

DS_TO_BASEDIR = {"motion": "deblur_nerf_motion", "defocus": "deblur_nerf_defocus"}

SBATCH_TMPL = """#!/bin/bash
#SBATCH --job-name=p10a_{vname}_{scene}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={log_dir}/p10a_{vname}_{ds}_{scene}_%j.out
#SBATCH --error={log_dir}/p10a_{vname}_{ds}_{scene}_%j.err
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
echo "[$(date)] === Phase 10a {vname} {ds}/{scene} ==="
python run.py "configs_phase10a/{ds}_{scene}_{vname}.yaml"

echo "[$(date)] === RESULT phase10a/{vname}/{ds}/{scene} ==="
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
psnr_dir = f"./output_phase10a/{{v}}/{{ds}}_{{scene}}/{{scene}}/psnr"
bef = br(f"{{psnr_dir}}/before_refine/final_result.json")
aft = br(f"{{psnr_dir}}/after_refine/final_result.json")
print(f"  before sharp={{f(bef.get('mean_psnr_sharp_frames_only'))}} lpips={{f4(bef.get('mean_lpips_sharp_frames_only'))}}")
print(f"  after  sharp={{f(aft.get('mean_psnr_sharp_frames_only'))}} lpips={{f4(aft.get('mean_lpips_sharp_frames_only'))}}")
PYEOF
"""

CFG_TMPL_NO_OVERRIDE = """inherit_from: ./configs/{base_dir}/{scene}.yaml
data:
  output: {out_root}/{vname}/{ds}_{scene}
"""

CFG_TMPL_COMPOSITE = """inherit_from: ./configs/{base_dir}/{scene}.yaml
data:
  output: {out_root}/{vname}/{ds}_{scene}
composite_blur: true
"""

def main():
    os.makedirs(CFG_DIR, exist_ok=True)
    os.makedirs(SB_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    n_cfg = n_sb = 0
    for ds, scenes in SCENES.items():
        for scene in scenes:
            for vname, env_overrides, comp_override in VARIANTS:
                # config
                cfg_path = f"{CFG_DIR}/{ds}_{scene}_{vname}.yaml"
                tmpl = CFG_TMPL_COMPOSITE if comp_override else CFG_TMPL_NO_OVERRIDE
                with open(cfg_path, "w") as fh:
                    fh.write(tmpl.format(
                        base_dir=DS_TO_BASEDIR[ds], scene=scene,
                        out_root=OUT_ROOT, vname=vname, ds=ds,
                    ))
                n_cfg += 1
                # sbatch — alternate partition by (scene_idx, vname) so each
                # scene's 4 variants split 2/2 across `all` (rtx_3090, 24GB)
                # and `all6000` (rtx_6000, 48GB). 12 jobs go to each partition.
                if vname in ("A0", "A2"):
                    partition, gpu_type = "all", "rtx_3090"
                else:
                    partition, gpu_type = "all6000", "rtx_6000"
                env_lines = "\n".join(f"export {k}={v}" for k, v in env_overrides.items())
                sb_path = f"{SB_DIR}/{ds}_{scene}_{vname}.sbatch"
                with open(sb_path, "w") as fh:
                    fh.write(SBATCH_TMPL.format(
                        vname=vname, scene=scene, ds=ds, root=ROOT,
                        log_dir=LOG_DIR, env_block=env_lines,
                        partition=partition, gpu_type=gpu_type,
                    ))
                os.chmod(sb_path, 0o755)
                n_sb += 1
    print(f"Generated {n_cfg} configs in {CFG_DIR}")
    print(f"Generated {n_sb} sbatches in {SB_DIR}")
    # Submit script: skip A0 blurbasket (already running as 177252).
    submit = f"{ROOT}/scripts_phase10a_submit.sh"
    with open(submit, "w") as fh:
        fh.write("#!/bin/bash\nset -e\ncd " + ROOT + "\n")
        for ds, scenes in SCENES.items():
            for scene in scenes:
                for vname, _, _ in VARIANTS:
                    if ds == "motion" and scene == "blurbasket" and vname == "A0":
                        fh.write(f"# skipped: 177252 already running\n")
                        continue
                    fh.write(f"sbatch sbatch_phase10a/{ds}_{scene}_{vname}.sbatch\n")
    os.chmod(submit, 0o755)
    print(f"Submit script: {submit}")

if __name__ == "__main__":
    main()

"""Phase 10c fanout: B5 (B4 + sw=2.0) + B5c (canonical refine replay on B5 ckpts).

B5 fixes the key before_refine gap on motion:
  - sw=2.0 matches the paper's `sharp_loss_weight_value` (vs the sw=10.0 used in
    Phase 10b which degraded motion before_refine by ~4 dB vs canonical Phase 9c)
  - BAGS_MIP_LAST_K=10 keeps the tail-K handoff regularizer that gave +1.41 dB
  - BAGS_CKPT_SAVE → saves before_refine ckpt for B5c canonical replay

B5c uses the canonical tree's `replay_refine_phase9c.py` on the B5 ckpts:
  - Replaces the regressed libA-AA final_refine with canonical Mapper.final_refine
  - Fixes the defocus after_refine collapse (after < before in all libA-AA runs)
  - Expected: defocus ≈ Phase 9c canonical = 28.07 dB; motion ≈ higher if B5
    before_refine is better than Phase 9c canonical before_refine (~28.22)
"""
import os

LIBAA = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
CANON = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM"
CFG_DIR = f"{LIBAA}/configs_phase10c"
SB_DIR  = f"{LIBAA}/sbatch_phase10c"
LOG_DIR = f"{LIBAA}/logs_phase10c"
OUT_ROOT = "./output_phase10c"
CKPT_ROOT = f"{LIBAA}/ckpts_phase10c"

SCENES = {
    "motion":  ["blurbasket", "blurgirl", "blurparterre"],
    "defocus": ["defocuscups", "defocussausage", "defocusseal"],
}

BASE_ENV = {
    "UNBLUR_RENDERER_REVERT": "1",
    "UNBLUR_AA_MIN_PX": "0",
    "BAGS_REFINE_DENSIFY": "0",
    "BAGS_MIP_LAST_K": "10",
}

DS_BASEDIR = {"motion": "deblur_nerf_motion", "defocus": "deblur_nerf_defocus"}

# B5 yaml: inherit base scene + sw=2.0 override + custom output
# Defocus already has sw=2.0 in its base config, so the override is a no-op
# there but keeps the configs uniform.
CFG_B5 = """inherit_from: ./configs/{base_dir}/{scene}.yaml
data:
  output: {out_root}/B5/{ds}_{scene}
sharp_loss_weight_value: 2.0
"""

# B5c yaml: inherit base scene + sw=2.0 + separate output dir (absolute path in libaa tree)
CFG_B5C = """inherit_from: ./configs/{base_dir}/{scene}.yaml
data:
  output: {libaa}/output_phase10c/B5c/{ds}_{scene}
sharp_loss_weight_value: 2.0
"""

SBATCH_B5 = """#!/bin/bash
#SBATCH --job-name=p10c_B5_{scene}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={log_dir}/p10c_B5_{ds}_{scene}_%j.out
#SBATCH --error={log_dir}/p10c_B5_{ds}_{scene}_%j.err
set -eo pipefail
cd {libaa}
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export MKL_INTERFACE_LAYER="${{MKL_INTERFACE_LAYER:-LP64}}"
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export LD_LIBRARY_PATH="$_ENV/lib/python3.10/site-packages/open3d:$_ENV/lib:${{LD_LIBRARY_PATH:-}}"
export TRANSFORMERS_CACHE="${{TRANSFORMERS_CACHE:-{libaa}/.cache/transformers}}"
export HF_HOME="${{HF_HOME:-{libaa}/.cache/huggingface}}"
mkdir -p "$TRANSFORMERS_CACHE" "$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export UNBLUR_SKIP_NR_IQA=1
{env_block}
export BAGS_CKPT_SAVE={ckpt_root}/{ds}_{scene}_B5.pt

echo "[$(date)] === Phase 10c B5 {ds}/{scene} (sw=2 + tail-K=10) ==="
python run.py "configs_phase10c/{ds}_{scene}_B5.yaml"

echo "[$(date)] === RESULT p10c/B5/{ds}/{scene} ==="
python <<'PYEOF'
import json, os
def br(p):
    if not os.path.exists(p): return {{}}
    try: return json.load(open(p))
    except Exception: return {{}}
def f(x): return f"{{x:.3f}}" if isinstance(x,(int,float)) else "  --  "
pdir = "./output_phase10c/B5/{ds}_{scene}/{scene}/psnr"
bef = br(f"{{pdir}}/before_refine/final_result.json")
aft = br(f"{{pdir}}/after_refine/final_result.json")
ckpt = "{ckpt_root}/{ds}_{scene}_B5.pt"
print(f"  before sharp={{f(bef.get('mean_psnr_sharp_frames_only'))}} lpips={{f(bef.get('mean_lpips_sharp_frames_only'))}}")
print(f"  after  sharp={{f(aft.get('mean_psnr_sharp_frames_only'))}} lpips={{f(aft.get('mean_lpips_sharp_frames_only'))}}")
print(f"  ckpt saved: {{os.path.exists(ckpt)}}")
PYEOF
"""

SBATCH_B5C = """#!/bin/bash
#SBATCH --job-name=p10c_B5c_{scene}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={log_dir}/p10c_B5c_{ds}_{scene}_%j.out
#SBATCH --error={log_dir}/p10c_B5c_{ds}_{scene}_%j.err
set -eo pipefail
cd {canon}
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export MKL_INTERFACE_LAYER="${{MKL_INTERFACE_LAYER:-LP64}}"
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export LD_LIBRARY_PATH="$_ENV/lib/python3.10/site-packages/open3d:$_ENV/lib:${{LD_LIBRARY_PATH:-}}"
export TRANSFORMERS_CACHE="${{TRANSFORMERS_CACHE:-{canon}/.cache/transformers}}"
export HF_HOME="${{HF_HOME:-{canon}/.cache/huggingface}}"
mkdir -p "$TRANSFORMERS_CACHE" "$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export UNBLUR_SKIP_NR_IQA=1

CKPT="{ckpt_root}/{ds}_{scene}_B5.pt"
if [ ! -f "$CKPT" ]; then
  echo "[B5c] ERROR: checkpoint not found: $CKPT — B5 must complete first"
  exit 1
fi

# Symlink mono_priors from B5 online output so canonical final_refine can load them
B5C_SCENE="{libaa}/output_phase10c/B5c/{ds}_{scene}/{scene}"
B5_SCENE="{libaa}/output_phase10c/B5/{ds}_{scene}/{scene}"
mkdir -p "$B5C_SCENE"
if [ -d "$B5_SCENE/mono_priors" ]; then
  ln -sfn "$B5_SCENE/mono_priors" "$B5C_SCENE/mono_priors"
fi

echo "[$(date)] === Phase 10c B5c {ds}/{scene} (canonical refine on B5 ckpt) ==="
python -u replay_refine_phase9c.py \\
  "{libaa}/configs_phase10c/{ds}_{scene}_B5c.yaml" \\
  "$CKPT"

echo "[$(date)] === RESULT p10c/B5c/{ds}/{scene} ==="
python <<'PYEOF'
import json, os
def br(p):
    if not os.path.exists(p): return {{}}
    try: return json.load(open(p))
    except Exception: return {{}}
def f(x): return f"{{x:.3f}}" if isinstance(x,(int,float)) else "  --  "
pdir = "{libaa}/output_phase10c/B5c/{ds}_{scene}/{scene}/psnr"
aft = br(f"{{pdir}}/after_refine/final_result.json")
print(f"  B5c after  sharp={{f(aft.get('mean_psnr_sharp_frames_only'))}} lpips={{f(aft.get('mean_lpips_sharp_frames_only'))}}")
PYEOF
"""

def main():
    os.makedirs(CFG_DIR, exist_ok=True)
    os.makedirs(SB_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CKPT_ROOT, exist_ok=True)

    env_block = "\n".join(f"export {k}={v}" for k, v in BASE_ENV.items())

    n = 0
    for ds, scenes in SCENES.items():
        for scene in scenes:
            # B5 config + sbatch
            with open(f"{CFG_DIR}/{ds}_{scene}_B5.yaml", "w") as fh:
                fh.write(CFG_B5.format(base_dir=DS_BASEDIR[ds], scene=scene,
                                        out_root=OUT_ROOT, ds=ds))
            with open(f"{SB_DIR}/{ds}_{scene}_B5.sbatch", "w") as fh:
                fh.write(SBATCH_B5.format(
                    scene=scene, ds=ds, libaa=LIBAA,
                    log_dir=LOG_DIR, env_block=env_block,
                    ckpt_root=CKPT_ROOT,
                ))
            os.chmod(f"{SB_DIR}/{ds}_{scene}_B5.sbatch", 0o755)

            # B5c config + sbatch
            with open(f"{CFG_DIR}/{ds}_{scene}_B5c.yaml", "w") as fh:
                fh.write(CFG_B5C.format(base_dir=DS_BASEDIR[ds], scene=scene,
                                         out_root=OUT_ROOT, ds=ds, libaa=LIBAA))
            with open(f"{SB_DIR}/{ds}_{scene}_B5c.sbatch", "w") as fh:
                fh.write(SBATCH_B5C.format(
                    scene=scene, ds=ds, libaa=LIBAA, canon=CANON,
                    log_dir=LOG_DIR, ckpt_root=CKPT_ROOT,
                ))
            os.chmod(f"{SB_DIR}/{ds}_{scene}_B5c.sbatch", 0o755)
            n += 1

    print(f"Generated {n*2} sbatches ({n} B5 + {n} B5c), {n*2} configs.")

    # B5 submit script (run immediately)
    submit_b5 = f"{LIBAA}/scripts_phase10c_submit_B5.sh"
    with open(submit_b5, "w") as fh:
        fh.write("#!/bin/bash\nset -e\ncd " + LIBAA + "\n")
        for ds, scenes in SCENES.items():
            for scene in scenes:
                fh.write(f"sbatch sbatch_phase10c/{ds}_{scene}_B5.sbatch\n")
    os.chmod(submit_b5, 0o755)
    print(f"B5 submit: {submit_b5}")

    # B5c submit script (run after B5 checkpoints are saved)
    submit_b5c = f"{LIBAA}/scripts_phase10c_submit_B5c.sh"
    with open(submit_b5c, "w") as fh:
        fh.write("#!/bin/bash\nset -e\ncd " + LIBAA + "\n")
        for ds, scenes in SCENES.items():
            for scene in scenes:
                fh.write(f"sbatch sbatch_phase10c/{ds}_{scene}_B5c.sbatch\n")
    os.chmod(submit_b5c, 0o755)
    print(f"B5c submit (run AFTER B5 ckpts saved): {submit_b5c}")

if __name__ == "__main__":
    main()

"""Phase 10d fanout: unified config across all blur types.

Goal: a single configuration that delivers improvements on both motion blur
and defocus blur. The design:

  C0  = Phase 10c B5 config (current best, no init Mip) — baseline reference
  C1  = B5 + BAGS_MIP_INIT=1 (Mip ON during init phase scale-3/2 stages)

BAGS_MIP_INIT rationale:
  The init phase (first-frame, 1050 iters) has NO tracking — the pose is fixed.
  So the pose-gradient contamination risk that makes online Mip hurt for motion
  does NOT apply here. Mip during init improves the initial gaussian foundation
  for all subsequent frames, helping both motion and defocus uniformly without
  any scene-type-specific tuning.

Both C0 and C1 save before_refine checkpoints for canonical refine replay
(Phase 10d-c), which fixes the defocus refine collapse.
"""
import os

LIBAA = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
CANON = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM"
CFG_DIR = f"{LIBAA}/configs_phase10d"
SB_DIR  = f"{LIBAA}/sbatch_phase10d"
LOG_DIR = f"{LIBAA}/logs_phase10d"
OUT_ROOT = "./output_phase10d"
CKPT_ROOT = f"{LIBAA}/ckpts_phase10d"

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

VARIANTS = [
    ("C0", {}),
    ("C1", {"BAGS_MIP_INIT": "1"}),
]

DS_BASEDIR = {"motion": "deblur_nerf_motion", "defocus": "deblur_nerf_defocus"}

CFG_TMPL = """inherit_from: ./configs/{base_dir}/{scene}.yaml
data:
  output: {out_root}/{vname}/{ds}_{scene}
sharp_loss_weight_value: 2.0
"""

CFG_REPLAY = """inherit_from: ./configs/{base_dir}/{scene}.yaml
data:
  output: {libaa}/output_phase10d/{vname}c/{ds}_{scene}
sharp_loss_weight_value: 2.0
"""

SBATCH_ONLINE = """#!/bin/bash
#SBATCH --job-name=p10d_{vname}_{scene}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={log_dir}/p10d_{vname}_{ds}_{scene}_%j.out
#SBATCH --error={log_dir}/p10d_{vname}_{ds}_{scene}_%j.err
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
export BAGS_CKPT_SAVE={ckpt_root}/{ds}_{scene}_{vname}.pt

echo "[$(date)] === Phase 10d {vname} {ds}/{scene} ==="
python run.py "configs_phase10d/{ds}_{scene}_{vname}.yaml"

echo "[$(date)] === RESULT p10d/{vname}/{ds}/{scene} ==="
python <<'PYEOF'
import json, os
def br(p):
    if not os.path.exists(p): return {{}}
    try: return json.load(open(p))
    except Exception: return {{}}
def f(x): return f"{{x:.3f}}" if isinstance(x,(int,float)) else "  --  "
pdir = "./output_phase10d/{vname}/{ds}_{scene}/{scene}/psnr"
bef = br(f"{{pdir}}/before_refine/final_result.json")
aft = br(f"{{pdir}}/after_refine/final_result.json")
ckpt = "{ckpt_root}/{ds}_{scene}_{vname}.pt"
print(f"  before sharp={{f(bef.get('mean_psnr_sharp_frames_only'))}} lpips={{f(bef.get('mean_lpips_sharp_frames_only'))}}")
print(f"  after  sharp={{f(aft.get('mean_psnr_sharp_frames_only'))}} lpips={{f(aft.get('mean_lpips_sharp_frames_only'))}}")
print(f"  ckpt={{os.path.exists(ckpt)}}")
PYEOF
"""

SBATCH_REPLAY = """#!/bin/bash
#SBATCH --job-name=p10d_{vname}c_{scene}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={log_dir}/p10d_{vname}c_{ds}_{scene}_%j.out
#SBATCH --error={log_dir}/p10d_{vname}c_{ds}_{scene}_%j.err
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

CKPT="{ckpt_root}/{ds}_{scene}_{vname}.pt"
if [ ! -f "$CKPT" ]; then
  echo "[ERROR] checkpoint not found: $CKPT — {vname} must complete first"
  exit 1
fi

# Symlink mono_priors from {vname} online output so canonical final_refine can load them
REPLAY_SCENE="{libaa}/output_phase10d/{vname}c/{ds}_{scene}/{scene}"
ONLINE_SCENE="{libaa}/output_phase10d/{vname}/{ds}_{scene}/{scene}"
mkdir -p "$REPLAY_SCENE"
if [ -d "$ONLINE_SCENE/mono_priors" ]; then
  ln -sfn "$ONLINE_SCENE/mono_priors" "$REPLAY_SCENE/mono_priors"
fi

echo "[$(date)] === Phase 10d {vname}c canonical refine {ds}/{scene} ==="
python -u replay_refine_phase9c.py \\
  "{libaa}/configs_phase10d/{ds}_{scene}_{vname}c.yaml" \\
  "$CKPT"

echo "[$(date)] === RESULT p10d/{vname}c/{ds}/{scene} ==="
python <<'PYEOF'
import json, os
def br(p):
    if not os.path.exists(p): return {{}}
    try: return json.load(open(p))
    except Exception: return {{}}
def f(x): return f"{{x:.3f}}" if isinstance(x,(int,float)) else "  --  "
pdir = "{libaa}/output_phase10d/{vname}c/{ds}_{scene}/{scene}/psnr"
aft = br(f"{{pdir}}/after_refine/final_result.json")
print(f"  {vname}c after  sharp={{f(aft.get('mean_psnr_sharp_frames_only'))}} lpips={{f(aft.get('mean_lpips_sharp_frames_only'))}}")
PYEOF
"""

def main():
    os.makedirs(CFG_DIR, exist_ok=True)
    os.makedirs(SB_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CKPT_ROOT, exist_ok=True)

    for vname, extra_env in VARIANTS:
        env = {**BASE_ENV, **extra_env}
        env_block = "\n".join(f"export {k}={v}" for k, v in env.items())
        for ds, scenes in SCENES.items():
            for scene in scenes:
                with open(f"{CFG_DIR}/{ds}_{scene}_{vname}.yaml", "w") as fh:
                    fh.write(CFG_TMPL.format(base_dir=DS_BASEDIR[ds], scene=scene,
                                              out_root=OUT_ROOT, vname=vname, ds=ds))
                with open(f"{CFG_DIR}/{ds}_{scene}_{vname}c.yaml", "w") as fh:
                    fh.write(CFG_REPLAY.format(base_dir=DS_BASEDIR[ds], scene=scene,
                                                out_root=OUT_ROOT, vname=vname, ds=ds,
                                                libaa=LIBAA))
                with open(f"{SB_DIR}/{ds}_{scene}_{vname}.sbatch", "w") as fh:
                    fh.write(SBATCH_ONLINE.format(
                        vname=vname, scene=scene, ds=ds, libaa=LIBAA,
                        log_dir=LOG_DIR, env_block=env_block, ckpt_root=CKPT_ROOT))
                os.chmod(f"{SB_DIR}/{ds}_{scene}_{vname}.sbatch", 0o755)
                with open(f"{SB_DIR}/{ds}_{scene}_{vname}c.sbatch", "w") as fh:
                    fh.write(SBATCH_REPLAY.format(
                        vname=vname, scene=scene, ds=ds, libaa=LIBAA, canon=CANON,
                        log_dir=LOG_DIR, ckpt_root=CKPT_ROOT))
                os.chmod(f"{SB_DIR}/{ds}_{scene}_{vname}c.sbatch", 0o755)

    print(f"Generated configs and sbatches in {CFG_DIR} and {SB_DIR}")

    for vname, _ in VARIANTS:
        s = f"{LIBAA}/scripts_phase10d_submit_{vname}.sh"
        with open(s, "w") as fh:
            fh.write("#!/bin/bash\nset -e\ncd " + LIBAA + "\n")
            for ds, scenes in SCENES.items():
                for scene in scenes:
                    fh.write(f"sbatch sbatch_phase10d/{ds}_{scene}_{vname}.sbatch\n")
        os.chmod(s, 0o755)
        print(f"  {vname} submit: {s}")

    for vname, _ in VARIANTS:
        s = f"{LIBAA}/scripts_phase10d_submit_{vname}c.sh"
        with open(s, "w") as fh:
            fh.write("#!/bin/bash\nset -e\ncd " + LIBAA + "\n")
            for ds, scenes in SCENES.items():
                for scene in scenes:
                    fh.write(f"sbatch sbatch_phase10d/{ds}_{scene}_{vname}c.sbatch\n")
        os.chmod(s, 0o755)
        print(f"  {vname}c submit (after ckpts): {s}")

if __name__ == "__main__":
    main()

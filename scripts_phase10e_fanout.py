"""Phase 10e fanout.

Two independent campaigns:

R1 — libA-AA-refine == canon-refine PARITY GATE.
  The Phase 10d after_refine numbers were produced by the CANON tree's
  final_refine (replay_refine_phase9c.py, cd BAGS-SLAM) because libA-AA's own
  final_refine had a defocus-collapse bug. The full canon-vs-libAA final_refine
  diff shows the entire behavioral delta is env-toggleable EXCEPT a hardcoded
  `deblur_fail: continue` skip — and Deblur-NeRF motion/defocus scenes have
  ZERO deblur_fail frames, so that skip is a no-op here. Therefore libA-AA
  refine with {BAGS_REFINE_LOSS_REVERT=1, BAGS_REFINE_DENSIFY=0,
  BAGS_REFINE_FILTER_3D=none} (Mip off) should reproduce canon C0c.
  R1 runs libA-AA replay_refine.py on the existing C0 before_refine ckpts and
  we compare to the existing output_phase10d/C0c numbers. Pass => libA-AA refine
  is now the Mip-capable, canon-equivalent offline path, unlocking offline Mip.

K  — online BAGS_MIP_LAST_K sweep {0,5,10,25,50,100}, before_refine-scored.
  Full online run per K (tail-K only touches online mapping). final_refine_iters
  is cut to 100 because we only read before_refine here.

2-job all6000 cap: submit R1 first (cheap replay), then K.
"""
import os

LIBAA = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
CFG_DIR = f"{LIBAA}/configs_phase10e"
SB_DIR  = f"{LIBAA}/sbatch_phase10e"
LOG_DIR = f"{LIBAA}/logs_phase10e"
CKPT_ROOT = f"{LIBAA}/ckpts_phase10d"          # reuse C0 before_refine ckpts
OUT_ROOT = f"{LIBAA}/output_phase10e"

# 1 motion + 1 defocus (the canonical smoke pair used throughout Phase 10).
SCENES = [("motion", "blurbasket"), ("defocus", "defocuscups")]
DS_BASEDIR = {"motion": "deblur_nerf_motion", "defocus": "deblur_nerf_defocus"}

K_VALUES = [0, 5, 10, 25, 50, 100]

# Canon-equivalent libA-AA refine flags (R1).
R1_ENV = {
    "BAGS_REFINE_LOSS_REVERT": "1",   # keep canon BAD/compute_losses (no _bags_refine_loss)
    "BAGS_REFINE_DENSIFY": "0",       # canon has no refine densify
    "BAGS_REFINE_FILTER_3D": "none",  # canon has no compute_3D_filter in refine
    # No BAGS_MIP_RAMP / UNBLUR_RENDERER_REVERT unset-default => Mip OFF in refine.
    "UNBLUR_RENDERER_REVERT": "1",
    "UNBLUR_AA_MIN_PX": "0",
}

# Online K-sweep base env (== Phase 10d C0 minus the fixed K).
K_BASE_ENV = {
    "UNBLUR_RENDERER_REVERT": "1",
    "UNBLUR_AA_MIN_PX": "0",
    "BAGS_REFINE_DENSIFY": "0",
}

CFG_REPLAY = """inherit_from: ./configs/{base_dir}/{scene}.yaml
data:
  output: {out_root}/R1/{ds}_{scene}
sharp_loss_weight_value: 2.0
"""

CFG_ONLINE = """inherit_from: ./configs/{base_dir}/{scene}.yaml
data:
  output: {out_root}/K{k}/{ds}_{scene}
sharp_loss_weight_value: 2.0
mapping:
  final_refine_iters: 100
"""

SB_HEAD = """#!/bin/bash
#SBATCH --job-name={job}
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --exclude=ivi-cn001,ivi-cn005,ivi-cn006,ivi-cn016,ivi-cn017
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={log_dir}/{job}_%j.out
#SBATCH --error={log_dir}/{job}_%j.err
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
"""

SB_R1_BODY = """
CKPT="{ckpt}"
if [ ! -f "$CKPT" ]; then echo "[ERROR] missing ckpt $CKPT"; exit 1; fi
# replay writes to a fresh R1 output dir with no mono_priors; the refine path
# loads online-phase depths. Symlink mono_priors from the C0 online output the
# ckpt came from (same fix the Phase 10d canon replay used).
REPLAY_SCENE="{out_root}/R1/{ds}_{scene}/{scene}"
ONLINE_SCENE="{libaa}/output_phase10d/C0/{ds}_{scene}/{scene}"
mkdir -p "$REPLAY_SCENE"
if [ -d "$ONLINE_SCENE/mono_priors" ]; then
  ln -sfn "$ONLINE_SCENE/mono_priors" "$REPLAY_SCENE/mono_priors"
else
  echo "[ERROR] missing online mono_priors: $ONLINE_SCENE/mono_priors"; exit 1
fi
echo "[$(date)] === Phase 10e R1 libA-AA-canon-refine {ds}/{scene} ==="
python -u replay_refine.py "configs_phase10e/R1_{ds}_{scene}.yaml" "$CKPT"
echo "[$(date)] === RESULT R1 {ds}/{scene} ==="
python <<'PYEOF'
import json, os
p="{out_root}/R1/{ds}_{scene}/{scene}/psnr/after_refine/final_result.json"
r=json.load(open(p)) if os.path.exists(p) else {{}}
print(f"  R1 {ds}/{scene} after sharp={{r.get('mean_psnr_sharp_frames_only','--')}}")
PYEOF
"""

SB_K_BODY = """
echo "[$(date)] === Phase 10e K={k} online {ds}/{scene} ==="
python run.py "configs_phase10e/K{k}_{ds}_{scene}.yaml"
echo "[$(date)] === RESULT K={k} {ds}/{scene} ==="
python <<'PYEOF'
import json, os
p="{out_root}/K{k}/{ds}_{scene}/{scene}/psnr/before_refine/final_result.json"
r=json.load(open(p)) if os.path.exists(p) else {{}}
print(f"  K={k} {ds}/{scene} before sharp={{r.get('mean_psnr_sharp_frames_only','--')}}")
PYEOF
"""


def env_block(d):
    return "\n".join(f"export {k}={v}" for k, v in d.items())


def main():
    for d in (CFG_DIR, SB_DIR, LOG_DIR, OUT_ROOT):
        os.makedirs(d, exist_ok=True)

    r1_submit, k_submit = [], []

    for ds, scene in SCENES:
        base_dir = DS_BASEDIR[ds]

        # ---- R1 parity ----
        with open(f"{CFG_DIR}/R1_{ds}_{scene}.yaml", "w") as fh:
            fh.write(CFG_REPLAY.format(base_dir=base_dir, scene=scene,
                                       out_root=OUT_ROOT, ds=ds))
        job = f"p10e_R1_{ds}_{scene}"
        ckpt = f"{CKPT_ROOT}/{ds}_{scene}_C0.pt"
        sb = (SB_HEAD.format(job=job, log_dir=LOG_DIR, libaa=LIBAA,
                             env_block=env_block(R1_ENV))
              + SB_R1_BODY.format(ckpt=ckpt, ds=ds, scene=scene, out_root=OUT_ROOT, libaa=LIBAA))
        path = f"{SB_DIR}/{job}.sbatch"
        with open(path, "w") as fh:
            fh.write(sb)
        os.chmod(path, 0o755)
        r1_submit.append(path)

        # ---- K sweep ----
        for k in K_VALUES:
            with open(f"{CFG_DIR}/K{k}_{ds}_{scene}.yaml", "w") as fh:
                fh.write(CFG_ONLINE.format(base_dir=base_dir, scene=scene,
                                           out_root=OUT_ROOT, ds=ds, k=k))
            job = f"p10e_K{k}_{ds}_{scene}"
            env = {**K_BASE_ENV, "BAGS_MIP_LAST_K": str(k)}
            sb = (SB_HEAD.format(job=job, log_dir=LOG_DIR, libaa=LIBAA,
                                 env_block=env_block(env))
                  + SB_K_BODY.format(k=k, ds=ds, scene=scene, out_root=OUT_ROOT))
            path = f"{SB_DIR}/{job}.sbatch"
            with open(path, "w") as fh:
                fh.write(sb)
            os.chmod(path, 0o755)
            k_submit.append(path)

    with open(f"{LIBAA}/scripts_phase10e_submit_R1.sh", "w") as fh:
        fh.write("#!/bin/bash\nset -e\ncd " + LIBAA + "\n")
        for p in r1_submit:
            fh.write(f"sbatch {p}\n")
    os.chmod(f"{LIBAA}/scripts_phase10e_submit_R1.sh", 0o755)

    with open(f"{LIBAA}/scripts_phase10e_submit_K.sh", "w") as fh:
        fh.write("#!/bin/bash\nset -e\ncd " + LIBAA + "\n")
        for p in k_submit:
            fh.write(f"sbatch {p}\n")
    os.chmod(f"{LIBAA}/scripts_phase10e_submit_K.sh", 0o755)

    print(f"R1 jobs: {len(r1_submit)}  ->  scripts_phase10e_submit_R1.sh")
    print(f"K  jobs: {len(k_submit)}  ->  scripts_phase10e_submit_K.sh")


if __name__ == "__main__":
    main()

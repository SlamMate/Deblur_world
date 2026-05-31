#!/bin/bash
#SBATCH --job-name=AB_refopt_arr
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_refopt_arr_%A_%a.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_refopt_arr_%A_%a.err

# refopt = refbags-d50 loss (BAGS upstream RGB + 0.05 mono-depth aux) BUT
# with the final_refine densification cycle DISABLED via BAGS_REFINE_DENSIFY=0:
# no densify_and_prune, no opacity reset. Hypothesis: the periphery floaters
# visible in after_refine renders are spawned by the BAGS densify/reset cycle
# operating with only ~50 keyframes of supervision (vs hundreds of COLMAP
# views in upstream BAGS), so pure optimization should preserve the clean
# before_refine geometry while still benefiting from the BAGS-faithful loss.
set -eo pipefail
mkdir -p /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-LP64}"
_ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam1
export LD_LIBRARY_PATH="$_ENV/lib/python3.10/site-packages/open3d:$_ENV/lib:${LD_LIBRARY_PATH:-}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/.cache/transformers}"
export HF_HOME="${HF_HOME:-/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/.cache/huggingface}"
mkdir -p "$TRANSFORMERS_CACHE" "$HF_HOME"
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
export UNBLUR_SKIP_NR_IQA=1
export UNBLUR_AA_MIN_PX=0.5
# Kill switch for final_refine densify+reset cycle (the variable under test).
export BAGS_REFINE_DENSIFY=0

SCENES=(blurbasket blurbuick blurcoffee blurdecoration blurgirl blurheron blurparterre blurpuppet blurstair)
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
CONFIG=configs/deblur_nerf_motion/${SCENE}_AB_refopt.yaml

echo "[$(date)] arr=$SLURM_ARRAY_TASK_ID scene=$SCENE node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "  BAGS_REFINE_DENSIFY=$BAGS_REFINE_DENSIFY  UNBLUR_AA_MIN_PX=$UNBLUR_AA_MIN_PX"

# Hook smoke: confirm the env-gated kill switch actually short-circuits
# _bags_refine_densify_step so no densify or reset_opacity gets called.
python -c "
import os, sys; sys.path.insert(0, '.')
os.environ['BAGS_REFINE_DENSIFY'] = '0'
from src.mapper import Mapper

class _G:
    n_densify = 0; n_reset = 0
    def densify_and_prune(self, *a, **k): self.n_densify += 1
    def reset_opacity(self, *a, **k): self.n_reset += 1
    def add_densification_stats(self, *a, **k): pass
    def compute_3D_filter(self, *a, **k): pass
    max_radii2D = None

class _M:
    BAGS_REFINE_DENSIFY_UNTIL = 15000
    BAGS_REFINE_DENSIFY_FROM = 500
    BAGS_REFINE_DENSIFY_INTERVAL = 100
    BAGS_REFINE_OPACITY_RESET = 3000
    gaussians = _G(); cameras = {}; opt_params = None
    gaussian_th = 0; gaussian_extent = 0; size_threshold = 1
    _bags_refine_densify_step = Mapper._bags_refine_densify_step

mp = _M()
for it in (100, 500, 600, 1000, 2000, 3000, 5000, 6000, 9000, 12000, 15000):
    mp._bags_refine_densify_step(it, [], [], [])
assert mp.gaussians.n_densify == 0, f'densify called {mp.gaussians.n_densify} times'
assert mp.gaussians.n_reset   == 0, f'reset called {mp.gaussians.n_reset} times'
print('REFOPT_HOOK_OK BAGS_REFINE_DENSIFY=0 short-circuits both densify and reset')
"

echo "[$(date)] running refopt: $CONFIG"
python run.py "$CONFIG"
echo "[$(date)] done scene=$SCENE"

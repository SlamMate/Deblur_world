#!/bin/bash
#SBATCH --job-name=AB_mipfull_refdense
#SBATCH --partition=all
#SBATCH --gres=gpu:rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_mipfull_refdense_%j.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_mipfull_refdense_%j.err

# Single-scene blurparterre smoke for the refine-stage densify+reset fix.
# Same family as mipfull (live filter_3D recompute + UNBLUR_AA_MIN_PX + BAGS
# refine extras) plus NEW: BAGS upstream-style densify_and_prune every 100
# iters until 15k + opacity reset every 3000 + compute_3D_filter after each
# densify. Loss formulation kept identical to mipfull (per user request).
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

SCENE=blurparterre
CONFIG=configs/deblur_nerf_motion/${SCENE}_AB_refdense.yaml

echo "[$(date)] scene=$SCENE node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "  UNBLUR_AA_MIN_PX=$UNBLUR_AA_MIN_PX"
python -c "
import sys; sys.path.insert(0, '.')
from src.mapper import Mapper
assert hasattr(Mapper, '_bags_refine_densify_step'), 'refine densify hook missing'
print('REFDENSE_HOOK_OK',
      'from=', Mapper.BAGS_REFINE_DENSIFY_FROM,
      'until=', Mapper.BAGS_REFINE_DENSIFY_UNTIL,
      'interval=', Mapper.BAGS_REFINE_DENSIFY_INTERVAL,
      'reset=', Mapper.BAGS_REFINE_OPACITY_RESET)
"

echo "[$(date)] running mipfull+refdense: $CONFIG"
python run.py "$CONFIG"
echo "[$(date)] done scene=$SCENE"

#!/bin/bash
#SBATCH --job-name=AB_nofilt_arr
#SBATCH --partition=all6000
#SBATCH --account=all6000users
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_nofilt_arr_%A_%a.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_nofilt_arr_%A_%a.err

# LIB A WITH AA + filter_3D DISABLED during online mapping. Tests whether
# filter_3D's world-space low-pass during online mapping is suppressing the
# gradient signal that grows sub-pixel Gaussians. BAGS_ONLINE_FILTER_3D=0
# short-circuits the two compute_3D_filter calls at mapper.py:486 (init
# densify) and ~1208 (online densify); filter_3D stays at shape 0 -> the
# shape-guard fallback in gaussian_model.py:174/183 returns plain
# scaling/opacity, so online renders are screen-space-AA only (via the
# rasterizer's antialiasing=True). final_refine is the other session's
# scope (env BAGS_REFINE_FILTER_3D, default "both"); we leave it at the
# default so eval renders still see the canonical compute_3D_filter at
# refinement start. Compare to baseline output_libA_AB/libA_AA/.
set -eo pipefail
mkdir -p logs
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

# The actual A/B knob:
export BAGS_ONLINE_FILTER_3D=0

SCENES=(blurball blurheron blurbuick)
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
CONFIG=configs/deblur_nerf_motion/${SCENE}_libAA_nofilter3d.yaml

echo "[$(date)] arr=$SLURM_ARRAY_TASK_ID scene=$SCENE node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[$(date)] BAGS_ONLINE_FILTER_3D=$BAGS_ONLINE_FILTER_3D  BAGS_REFINE_FILTER_3D=${BAGS_REFINE_FILTER_3D:-<default both>}"
python -c "
import torch, diff_gaussian_rasterization
print('cap', torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))
print('rasterizer:', diff_gaussian_rasterization._C.__file__)
print('settings fields:', diff_gaussian_rasterization.GaussianRasterizationSettings._fields)
assert 'antialiasing' in diff_gaussian_rasterization.GaussianRasterizationSettings._fields, 'expected 14-field AA-merged NamedTuple'
print('AA_MERGE_KERNEL_OK')
"

echo "[$(date)] running LIB A WITH AA + ONLINE filter_3D OFF: $CONFIG"
python run.py "$CONFIG"
echo "[$(date)] done scene=$SCENE"

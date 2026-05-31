#!/bin/bash
#SBATCH --job-name=AB_libAA_arr
#SBATCH --partition=all6000
#SBATCH --account=all6000users
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_libAA_arr_%A_%a.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_libAA_arr_%A_%a.err

# LIB A WITH AA arm of Phase-2c sweep. splat-slam1 env, libA-dgr-aa-pose
# .so (graphdeco-inria dr_aa cov2D AA + w-pose SE(3) pose Jacobian),
# renderer patched with `antialiasing=True`. Scene picked by
# SLURM_ARRAY_TASK_ID. blurball already done (job 170894, mean_psnr=29.82),
# so the array indexes the remaining 9 scenes. NOTE: BAGS-SLAM mapping uses
# BAGS which is built on mip-splatting; expect small/no PSNR delta from
# dr_aa AA on top — the headline metric for AA is LPIPS, not PSNR.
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

SCENES=(blurbasket blurbuick blurcoffee blurdecoration blurgirl blurheron blurparterre blurpuppet blurstair)
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
CONFIG=configs/deblur_nerf_motion/${SCENE}_AB_libA_AA.yaml

echo "[$(date)] arr=$SLURM_ARRAY_TASK_ID scene=$SCENE node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
python -c "
import torch, diff_gaussian_rasterization
print('cap', torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))
print('rasterizer:', diff_gaussian_rasterization._C.__file__)
print('settings fields:', diff_gaussian_rasterization.GaussianRasterizationSettings._fields)
assert 'antialiasing' in diff_gaussian_rasterization.GaussianRasterizationSettings._fields, 'expected 14-field AA-merged NamedTuple'
print('AA_MERGE_KERNEL_OK')
"

echo "[$(date)] running LIB A WITH AA: $CONFIG"
python run.py "$CONFIG"
echo "[$(date)] done scene=$SCENE"

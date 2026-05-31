#!/bin/bash
#SBATCH --job-name=AB_defAA_arr
#SBATCH --partition=all6000
#SBATCH --account=all6000users
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_defAA_arr_%A_%a.out
#SBATCH --error=/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/logs/AB_defAA_arr_%A_%a.err

# DEFOCUS canonical baseline: LIB A WITH AA, filter_3D on at canonical
# densify-coupled cadence. No env knobs (BAGS_ONLINE_FILTER_3D defaults to "1"
# -> sites at mapper.py:486 and 1206 fire; BAGS_KF_FILTER_3D defaults to "0"
# -> add_next_kf gate inert; BAGS_REFINE_FILTER_3D defaults to "both"). 11
# scenes from Deblur-NeRF real_defocus_blur. Pairs with the nofilter3d array
# to A/B the +1.33 PSNR online benefit observed on motion blur.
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

SCENES=(defocusbush defocuscake defocuscaps defocuscisco defocuscoral defocuscupcake defocuscups defocusdaisy defocussausage defocusseal defocustools)
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
CONFIG=configs/deblur_nerf_defocus/${SCENE}_AB_libA_AA.yaml

echo "[$(date)] arr=$SLURM_ARRAY_TASK_ID scene=$SCENE node=$(hostname) gpu=$(nvidia-smi -L | head -1)"
echo "[$(date)] BAGS_ONLINE_FILTER_3D=${BAGS_ONLINE_FILTER_3D:-<default 1>}  BAGS_KF_FILTER_3D=${BAGS_KF_FILTER_3D:-<default 0>}  BAGS_REFINE_FILTER_3D=${BAGS_REFINE_FILTER_3D:-<default both>}"
python -c "
import torch, diff_gaussian_rasterization
print('cap', torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))
print('rasterizer:', diff_gaussian_rasterization._C.__file__)
print('settings fields:', diff_gaussian_rasterization.GaussianRasterizationSettings._fields)
assert 'antialiasing' in diff_gaussian_rasterization.GaussianRasterizationSettings._fields, 'expected 14-field AA-merged NamedTuple'
print('AA_MERGE_KERNEL_OK')
"

echo "[$(date)] running DEFOCUS canonical (filter_3D on, lazy-on-densify): $CONFIG"
python run.py "$CONFIG"
echo "[$(date)] done scene=$SCENE"

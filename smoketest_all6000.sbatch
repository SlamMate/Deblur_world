#!/bin/bash
#SBATCH --job-name=mamba_smoke
#SBATCH --partition=all6000
#SBATCH --account=all6000users
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/mamba_smoke_%j.out
#SBATCH --error=logs/mamba_smoke_%j.err

set -eo pipefail
mkdir -p logs
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-LP64}"
export LD_LIBRARY_PATH="/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam/lib:${LD_LIBRARY_PATH:-}"

echo "[$(date)] node=$(hostname)"
python scripts/mamba_smoketest.py
rc=$?
echo "[$(date)] smoke exit code = $rc"
exit $rc

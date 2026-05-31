#!/bin/bash
set -e
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
sbatch sbatch_phase10d/motion_blurbasket_C1c.sbatch
sbatch sbatch_phase10d/motion_blurgirl_C1c.sbatch
sbatch sbatch_phase10d/motion_blurparterre_C1c.sbatch
sbatch sbatch_phase10d/defocus_defocuscups_C1c.sbatch
sbatch sbatch_phase10d/defocus_defocussausage_C1c.sbatch
sbatch sbatch_phase10d/defocus_defocusseal_C1c.sbatch

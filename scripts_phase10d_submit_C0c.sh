#!/bin/bash
set -e
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
sbatch sbatch_phase10d/motion_blurbasket_C0c.sbatch
sbatch sbatch_phase10d/motion_blurgirl_C0c.sbatch
sbatch sbatch_phase10d/motion_blurparterre_C0c.sbatch
sbatch sbatch_phase10d/defocus_defocuscups_C0c.sbatch
sbatch sbatch_phase10d/defocus_defocussausage_C0c.sbatch
sbatch sbatch_phase10d/defocus_defocusseal_C0c.sbatch

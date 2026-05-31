#!/bin/bash
set -e
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
sbatch sbatch_phase10c/motion_blurbasket_B5c.sbatch
sbatch sbatch_phase10c/motion_blurgirl_B5c.sbatch
sbatch sbatch_phase10c/motion_blurparterre_B5c.sbatch
sbatch sbatch_phase10c/defocus_defocuscups_B5c.sbatch
sbatch sbatch_phase10c/defocus_defocussausage_B5c.sbatch
sbatch sbatch_phase10c/defocus_defocusseal_B5c.sbatch

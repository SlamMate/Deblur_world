#!/bin/bash
set -e
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_R1_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_R1_defocus_defocuscups.sbatch

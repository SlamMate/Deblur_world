#!/bin/bash
set -e
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K0_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K5_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K10_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K25_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K50_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K100_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K0_defocus_defocuscups.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K5_defocus_defocuscups.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K10_defocus_defocuscups.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K25_defocus_defocuscups.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K50_defocus_defocuscups.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase10e/p10e_K100_defocus_defocuscups.sbatch

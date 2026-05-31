#!/bin/bash
set -e
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11d/p11d_K01_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11d/p11d_K03_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11d/p11d_K3_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11d/p11d_K10_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11d/p11d_K01_defocus_defocuscups.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11d/p11d_K03_defocus_defocuscups.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11d/p11d_K3_defocus_defocuscups.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11d/p11d_K10_defocus_defocuscups.sbatch

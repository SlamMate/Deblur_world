#!/bin/bash
set -e
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11/p11b_DMRfull_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11/p11b_DMRpolish_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11/p11b_DMRfull_defocus_defocuscups.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11/p11b_DMRpolish_defocus_defocuscups.sbatch

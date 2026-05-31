#!/bin/bash
set -e
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11e/p11e_CANON_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11e/p11e_FULLdmr_motion_blurbasket.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11e/p11e_CANON_defocus_defocuscups.sbatch
sbatch /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/sbatch_phase11e/p11e_FULLdmr_defocus_defocuscups.sbatch

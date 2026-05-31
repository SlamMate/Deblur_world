"""Canonical BAGS train.py replay-only, seeded from our before_refine.pt ckpt.

GT = EVSSM-deblurred KF RGB (already what our ckpt stores in cam.original_image
when fake_sharp=True in the upstream SLAM run). Loss is computed against that
deblurred GT — no blurry-input contract, no BAGS blur-kernel composite branch.
This isolates "canonical BAGS offline (mip-splat renderer + their lr/densify
schedule) vs ours, on identical starting Gaussians, with deblurred supervision."
"""

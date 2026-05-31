#!/usr/bin/env python3
"""Aggregate weight=10 Deblur-NeRF motion results vs paper Tab 5.

Reports BOTH the all-keyframe PSNR and the paper-comparable
sharp-frames-only PSNR/SSIM/LPIPS (Deblur-NeRF held-out sharp views).
"""
import json, os, statistics, sys

MOTION = ["blurball", "blurbasket", "blurbuick", "blurcoffee", "blurdecoration",
          "blurgirl", "blurheron", "blurparterre", "blurpuppet", "blurstair"]
ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM"


def grab(scene):
    f = os.path.join(ROOT, "output", scene, "psnr", "after_refine", "final_result.json")
    if not os.path.isfile(f):
        return None
    try:
        return json.load(open(f))
    except Exception as e:
        return {"_err": str(e)}


def main():
    print("==== Deblur-NeRF MOTION, sharp_loss_weight_value=10.0 ====")
    print("Paper Tab 5: PSNR 29.49 / SSIM 0.9213 / LPIPS 0.0728 (sharp-frames-only protocol)")
    print(f"{'scene':<15}{'allKF_PSNR':>11}{'sharpPSNR':>11}{'sharpSSIM':>10}{'sharpLPIPS':>11}{'#sharp/#kf':>12}")
    aP, sP, sS, sL = [], [], [], []
    for s in MOTION:
        d = grab(s)
        if d is None:
            print(f"{s:<15}{'MISSING':>11}")
            continue
        if "_err" in d:
            print(f"{s:<15}  ERR {d['_err']}")
            continue
        a = d.get("mean_psnr")
        p = d.get("mean_psnr_sharp_frames_only")
        ss = d.get("mean_ssim_sharp_frames_only")
        sl = d.get("mean_lpips_sharp_frames_only")
        n = d.get("num_sharp_frames_evaluated")
        tk = d.get("total_keyframes")
        if a is not None:
            aP.append(a)
        if p is not None:
            sP.append(p)
        if ss is not None:
            sS.append(ss)
        if sl is not None:
            sL.append(sl)
        nan = float("nan")
        print(f"{s:<15}{(a if a is not None else nan):>11.3f}"
              f"{(p if p is not None else nan):>11.3f}"
              f"{(ss if ss is not None else nan):>10.4f}"
              f"{(sl if sl is not None else nan):>11.4f}"
              f"{(f'{n}/{tk}' if n is not None else 'n/a'):>12}")
    print("-" * 70)
    nan = float("nan")
    print(f"{'MEAN ('+str(len(sP))+'/10)':<15}"
          f"{(statistics.mean(aP) if aP else nan):>11.3f}"
          f"{(statistics.mean(sP) if sP else nan):>11.3f}"
          f"{(statistics.mean(sS) if sS else nan):>10.4f}"
          f"{(statistics.mean(sL) if sL else nan):>11.4f}")
    if sP:
        print(f"\nSharp-frames-only PSNR mean = {statistics.mean(sP):.3f} "
              f"(paper 29.49, delta {statistics.mean(sP)-29.49:+.3f})")


if __name__ == "__main__":
    sys.exit(main())

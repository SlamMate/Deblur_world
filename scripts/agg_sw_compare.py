#!/usr/bin/env python3
"""Side-by-side: weight=2 (output_sw2) vs weight=10 (output) vs paper Tab 5,
all using the fixed sharp-frames-only PSNR (Deblur-NeRF held-out sharp views)."""
import json, os, statistics

MOTION = ["blurball", "blurbasket", "blurbuick", "blurcoffee", "blurdecoration",
          "blurgirl", "blurheron", "blurparterre", "blurpuppet", "blurstair"]
ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM"


def grab(base, scene):
    f = os.path.join(ROOT, base, scene, "psnr", "after_refine", "final_result.json")
    if not os.path.isfile(f):
        return None
    try:
        return json.load(open(f))
    except Exception:
        return None


def sharp(d):
    if not d:
        return None, None, None
    return (d.get("mean_psnr_sharp_frames_only"),
            d.get("mean_ssim_sharp_frames_only"),
            d.get("mean_lpips_sharp_frames_only"))


def allkf(d):
    return d.get("mean_psnr") if d else None


def main():
    print("==== Deblur-NeRF MOTION: sharp-frames-only PSNR (paper Tab 5 protocol) ====")
    print("Paper Tab 5 mean: PSNR 29.49 / SSIM 0.9213 / LPIPS 0.0728\n")
    hdr = f"{'scene':<15}{'w2_allKF':>10}{'w2_sharp':>10}{'w10_allKF':>11}{'w10_sharp':>11}"
    print(hdr)
    print("-" * len(hdr))
    w2s, w10s, w2a, w10a = [], [], [], []
    w2ss, w2sl, w10ss, w10sl = [], [], [], []
    for s in MOTION:
        d2 = grab("output_sw2", s)
        d10 = grab("output", s)
        p2, s2, l2 = sharp(d2)
        p10, s10, l10 = sharp(d10)
        a2, a10 = allkf(d2), allkf(d10)
        for lst, v in ((w2a, a2), (w10a, a10), (w2s, p2), (w10s, p10),
                       (w2ss, s2), (w2sl, l2), (w10ss, s10), (w10sl, l10)):
            if v is not None:
                lst.append(v)
        nan = float("nan")
        print(f"{s:<15}{(a2 if a2 is not None else nan):>10.3f}"
              f"{(p2 if p2 is not None else nan):>10.3f}"
              f"{(a10 if a10 is not None else nan):>11.3f}"
              f"{(p10 if p10 is not None else nan):>11.3f}")
    print("-" * len(hdr))
    nan = float("nan")
    m = lambda L: statistics.mean(L) if L else nan
    print(f"{'MEAN':<15}{m(w2a):>10.3f}{m(w2s):>10.3f}{m(w10a):>11.3f}{m(w10s):>11.3f}")
    print(f"\n{'config':<22}{'sharpPSNR':>10}{'sharpSSIM':>11}{'sharpLPIPS':>12}{'  n_scenes'}")
    print(f"{'weight=2  (sharp)':<22}{m(w2s):>10.3f}{m(w2ss):>11.4f}{m(w2sl):>12.4f}   {len(w2s)}/10")
    print(f"{'weight=10 (sharp)':<22}{m(w10s):>10.3f}{m(w10ss):>11.4f}{m(w10sl):>12.4f}   {len(w10s)}/10")
    print(f"{'paper Tab 5':<22}{29.49:>10.3f}{0.9213:>11.4f}{0.0728:>12.4f}")
    if w2s:
        print(f"\nweight=2  delta vs paper PSNR: {m(w2s)-29.49:+.3f}")
    if w10s:
        print(f"weight=10 delta vs paper PSNR: {m(w10s)-29.49:+.3f}")


if __name__ == "__main__":
    main()

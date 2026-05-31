#!/usr/bin/env python3
"""Harvest the mcd_hcd_sync_s2r16 fake_sharp/deblur 2x2 ablation.

Per variant save_dir = output/MCD_ablation/<variant>/mcd_hcd_sync_s2r16:
  ATE RMSE  <- traj/metrics_{kf,full}_traj.txt  (dict 'rmse': X) / traj_full_*.npz
  PSNR/SSIM/LPIPS <- psnr/after_refine/final_result.json (all-keyframe; MCD
                     has no hold= sharp split so sharp-only is absent)
  qualitative video <- global_mapping.mp4 / global_panoramic.mp4 / online_plots/
"""
import json, os, re, glob, statistics

ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM"
SCENE = "mcd_hcd_sync_s2r16"
# (label, fake_sharp, deblur)
VARIANTS = [
    ("full  (after) ", True,  True),
    ("no_fakesharp  ", False, True),
    ("no_deblur     ", True,  False),
    ("baseline(befor)", False, False),
]
DIRS = {"full  (after) ": "full", "no_fakesharp  ": "no_fakesharp",
        "no_deblur     ": "no_deblur", "baseline(befor)": "baseline"}


def sd(label):
    return os.path.join(ROOT, "output", "MCD_ablation", DIRS[label], SCENE)


def ate_from_txt(path):
    if not os.path.isfile(path):
        return None
    txt = open(path, errors="ignore").read()
    m = re.search(r"'rmse':\s*([0-9.eE+\-]+)", txt)
    return float(m.group(1)) if m else None


def ate_from_npz(save_dir):
    import numpy as np
    for f in glob.glob(os.path.join(save_dir, "traj", "traj_full_*.npz")):
        try:
            return float(np.load(f, allow_pickle=True)["ate_rmse"])
        except Exception:
            pass
    return None


def render_metrics(save_dir):
    f = os.path.join(save_dir, "psnr", "after_refine", "final_result.json")
    if not os.path.isfile(f):
        return None, None, None
    try:
        d = json.load(open(f))
        return d.get("mean_psnr"), d.get("mean_ssim"), d.get("mean_lpips")
    except Exception:
        return None, None, None


def videos(save_dir):
    mp4 = sorted(os.path.basename(x) for x in glob.glob(os.path.join(save_dir, "*.mp4")))
    n_png = len(glob.glob(os.path.join(save_dir, "online_plots", "*.png")))
    return mp4, n_png


def fmt(v, p=4):
    return f"{v:.{p}f}" if isinstance(v, (int, float)) else "  --  "


def main():
    print("==== MCD mcd_hcd_sync_s2r16 ablation: fake_sharp x deblur ====")
    hdr = (f"{'variant':<16}{'fs':>4}{'dbl':>5}{'kf_ATE':>10}{'full_ATE':>10}"
           f"{'PSNR':>9}{'SSIM':>9}{'LPIPS':>9}")
    print(hdr)
    print("-" * len(hdr))
    for label, fs, dbl in VARIANTS:
        s = sd(label)
        kf = ate_from_txt(os.path.join(s, "traj", "metrics_kf_traj.txt"))
        ful = ate_from_txt(os.path.join(s, "traj", "metrics_full_traj.txt"))
        if ful is None:
            ful = ate_from_npz(s)
        ps, ss, lp = render_metrics(s)
        print(f"{label:<16}{('Y' if fs else 'N'):>4}{('Y' if dbl else 'N'):>5}"
              f"{fmt(kf):>10}{fmt(ful):>10}{fmt(ps,3):>9}{fmt(ss):>9}{fmt(lp):>9}")
    print("-" * len(hdr))
    print("\nQualitative videos (for the paper figure):")
    for label, _, _ in VARIANTS:
        s = sd(label)
        mp4, npng = videos(s)
        tag = DIRS[label]
        if mp4 or npng:
            print(f"  [{tag}] {s}")
            for v in mp4:
                print(f"      - {v}")
            if npng:
                print(f"      - online_plots/ ({npng} frames)")
        else:
            print(f"  [{tag}] (no video yet) {s}")


if __name__ == "__main__":
    main()

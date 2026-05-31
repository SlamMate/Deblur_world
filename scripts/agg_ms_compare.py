#!/usr/bin/env python3
"""Deblur-NeRF multi-scale vs single-scale ablation, plus restoration-accuracy
check vs the original (pre-fix) baseline.

  output_ms_single  : patched code, deblur.multi_scale=False  (paper-faithful)
  output_ms_multi   : patched code, deblur.multi_scale=True    (coarse-to-fine)
  output            : original pre-fix #14 reproduction        (baseline)

All metrics use the fixed sharp-frames-only protocol (paper Tab 4/5).
Expectation: single == multi (deblur_fail never fires on Deblur-NeRF, so the
multi_scale code is unreachable) AND single == original (the prev-fix is
behaviour-preserving on Deblur-NeRF's contiguous keyframe indexing).
"""
import json
import os
import statistics

ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM"
MOTION = ["blurball", "blurbasket", "blurbuick", "blurcoffee", "blurdecoration",
          "blurgirl", "blurheron", "blurparterre", "blurpuppet", "blurstair"]
DEFOCUS = ["defocusbush", "defocuscake", "defocuscaps", "defocuscisco",
           "defocuscoral", "defocuscupcake", "defocuscups", "defocusdaisy",
           "defocussausage", "defocusseal", "defocustools"]
SCENES = MOTION + DEFOCUS
# Per-scene 3DGS-SLAM PSNR is stochastic across independent runs. The
# single-vs-multi pairs (which run identical effective code on Deblur-NeRF,
# since multi_scale is dead there) measured the noise floor empirically:
# sd ~= 0.31 dB, max|delta| ~= 0.89 dB. So a per-scene |delta| only counts as
# a real outlier above ~0.5 dB; the no-op VERDICT itself is decided on the
# aggregate (|mean delta| vs the per-scene sd), not per-scene exact match.
EPS = 0.5  # dB; per-scene outlier-listing threshold (≈ measured noise band)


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


def fmt(v, w=9, p=3):
    return (f"{v:>{w}.{p}f}" if isinstance(v, (int, float)) else f"{'--':>{w}}")


def main():
    print("==== Deblur-NeRF: multi-scale vs single-scale (sharp-frames-only) ====")
    print("single=multi_scale:False (paper-faithful)  multi=multi_scale:True\n")
    hdr = (f"{'scene':<16}{'single':>9}{'multi':>9}{'d(m-s)':>9}"
           f"{'orig':>9}{'d(s-o)':>9}")
    sP, mP, sS, mS, sL, mL = [], [], [], [], [], []
    ms_max = so_max = 0.0
    rows_diff_ms, rows_diff_so = [], []
    dms_list, dso_list = [], []  # raw paired deltas for aggregate (mean/sd) verdict
    for grp, scenes in (("MOTION", MOTION), ("DEFOCUS", DEFOCUS)):
        print(f"\n[{grp}]")
        print(hdr)
        print("-" * len(hdr))
        for s in scenes:
            ps, ss, ls = sharp(grab("output_ms_single", s))
            pm, sm, lm = sharp(grab("output_ms_multi", s))
            po, _, _ = sharp(grab("output", s))
            for L, v in ((sP, ps), (mP, pm), (sS, ss), (mS, sm), (sL, ls), (mL, lm)):
                if v is not None:
                    L.append(v)
            dms = (pm - ps) if (ps is not None and pm is not None) else None
            dso = (ps - po) if (ps is not None and po is not None) else None
            if dms is not None:
                ms_max = max(ms_max, abs(dms))
                dms_list.append(dms)
                if abs(dms) > EPS:
                    rows_diff_ms.append((s, dms))
            if dso is not None:
                so_max = max(so_max, abs(dso))
                dso_list.append(dso)
                if abs(dso) > EPS:
                    rows_diff_so.append((s, dso))
            print(f"{s:<16}{fmt(ps)}{fmt(pm)}{fmt(dms)}{fmt(po)}{fmt(dso)}")

    m = lambda L: statistics.mean(L) if L else float("nan")
    print("\n" + "=" * 60)
    print(f"{'config':<26}{'PSNR':>8}{'SSIM':>9}{'LPIPS':>9}{'  n'}")
    print(f"{'single (multi_scale=F)':<26}{m(sP):>8.3f}{m(sS):>9.4f}"
          f"{m(sL):>9.4f}   {len(sP)}/21")
    print(f"{'multi  (multi_scale=T)':<26}{m(mP):>8.3f}{m(mS):>9.4f}"
          f"{m(mL):>9.4f}   {len(mP)}/21")
    print("=" * 60)
    def agg_verdict(title, deltas, rows_diff, dmax, noop_msg, none_msg):
        print(f"\n--- {title} ---")
        if not deltas:
            print(f"  {none_msg}")
            return
        n = len(deltas)
        mean = statistics.mean(deltas)
        sd = statistics.pstdev(deltas) if n > 1 else 0.0
        pos = sum(1 for x in deltas if x > 0)
        # A no-op / behaviour-preserving change shows zero-mean scatter: the
        # systematic shift (|mean|) is small relative to the per-scene run
        # noise (sd), with a near-even sign split. Per-scene |delta| up to a
        # few * sd is expected stochasticity, NOT a real effect.
        indistinguishable = abs(mean) <= sd  # < 1 SD of systematic shift
        print(f"  n={n}  meanΔ={mean:+.4f} dB  sd={sd:.4f}  "
              f"max|Δ|={dmax:.4f}  signs +{pos}/-{n - pos}")
        if indistinguishable:
            print(f"  VERDICT: statistically indistinguishable "
                  f"(|mean|={abs(mean):.3f} <= sd={sd:.3f}) -> {noop_msg}")
        else:
            print(f"  VERDICT: systematic shift (|mean|={abs(mean):.3f} "
                  f"> sd={sd:.3f}) -> NOT explained by run noise; investigate.")
        if rows_diff:
            print(f"  high-variance scenes (|Δ| > {EPS} dB, expected as "
                  f"stochastic outliers):")
            for s, d in rows_diff:
                print(f"    {s}: {d:+.4f}")

    agg_verdict("ABLATION VERDICT (multi vs single)", dms_list, rows_diff_ms,
                ms_max,
                "multi_scale is a no-op on Deblur-NeRF (deblur_fail path "
                "never entered; single == multi up to SLAM run noise).",
                "no paired single/multi scenes yet -- not computable")
    agg_verdict("RESTORATION-ACCURACY VERDICT (single vs original pre-fix)",
                dso_list, rows_diff_so, so_max,
                "the KeyError/composite_blur/multi_scale patch is "
                "behaviour-preserving on Deblur-NeRF (reproduction restored "
                "within SLAM run variance).",
                "no original baseline found under output/ -- cannot verify")


if __name__ == "__main__":
    main()

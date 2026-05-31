"""Phase 10b aggregator: 5-variant smart-Mip table per scene + paper deltas.

Goal column: ΔPaper = (B* after_refine) − paper. Positive = beats canonical.
"""
import json, os

OUT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA/output_phase10b"
PAPER_M = 29.49
PAPER_D = 27.45
CANON_M = 29.39   # Phase 9c measured
CANON_D = 28.07

SCENES = {
    "motion":  ["blurbasket", "blurgirl", "blurparterre"],
    "defocus": ["defocuscups", "defocussausage", "defocusseal"],
}
VARIANTS = ["B0", "B1", "B2", "B3", "B4"]
DESC = {
    "B0": "baseline (Mip off)",
    "B1": "+refine ramp",
    "B2": "+online ramp",
    "B3": "full smart",
    "B4": "handoff only",
}

def br(p):
    if not os.path.exists(p): return {}
    try: return json.load(open(p))
    except Exception: return {}
def f(x):  return f"{x:6.2f}" if isinstance(x,(int,float)) else "  --  "
def s(x):  return f"{x:+5.2f}" if isinstance(x,(int,float)) else " --  "

def load(v, ds, sc, stage):
    p = f"{OUT}/{v}/{ds}_{sc}/{sc}/psnr/{stage}/final_result.json"
    d = br(p)
    return d.get("mean_psnr_sharp_frames_only"), d.get("mean_lpips_sharp_frames_only")

def section(ds, scenes, paper, canon):
    print(f"\n=== {ds.upper()} — sharp_psnr (Deblur-NeRF hold=7) ===")
    print(f"{'Phase 10b: BEAT canonical = ' + str(canon) + ' (paper = ' + str(paper) + ')':>80s}")
    print()
    hdr = f"{'scene':>14s} | " + " | ".join(f"{v+' bef':>7s} {v+' aft':>7s}" for v in VARIANTS)
    print(hdr); print("-"*len(hdr))
    sums = {(v,st): [] for v in VARIANTS for st in ("bef","aft")}
    for sc in scenes:
        row = [f"{sc:>14s}"]
        for v in VARIANTS:
            b,_ = load(v, ds, sc, "before_refine")
            a,_ = load(v, ds, sc, "after_refine")
            row.append(f"{f(b)} {f(a)}")
            if isinstance(b,(int,float)): sums[(v,"bef")].append(b)
            if isinstance(a,(int,float)): sums[(v,"aft")].append(a)
        print(" | ".join(row))
    print("-"*len(hdr))
    means_row = [f"{'mean':>14s}"]
    means = {}
    for v in VARIANTS:
        bm = sum(sums[(v,"bef")])/len(sums[(v,"bef")]) if sums[(v,"bef")] else None
        am = sum(sums[(v,"aft")])/len(sums[(v,"aft")]) if sums[(v,"aft")] else None
        means[v] = am
        means_row.append(f"{f(bm)} {f(am)}")
    print(" | ".join(means_row))
    print()
    print(f"{'variant':>14s} | {'after mean':>10s} | {'Δcanon':>7s} | {'Δpaper':>7s} | {'beat?':>6s}")
    print("-"*60)
    for v in VARIANTS:
        am = means[v]
        dc = s(am-canon) if isinstance(am,(int,float)) else " --  "
        dp = s(am-paper) if isinstance(am,(int,float)) else " --  "
        beat = "YES" if isinstance(am,(int,float)) and am > canon else ("--" if not isinstance(am,(int,float)) else "no")
        print(f"{v + ' ' + DESC[v]:>14s} | {f(am):>10s} | {dc:>7s} | {dp:>7s} | {beat:>6s}")

print("Phase 10b — smart Mip-Splatting for BPN multi-scale alignment")
print("  All variants: UNBLUR_RENDERER_REVERT=1 + BAGS_REFINE_DENSIFY=0 (Phase 8b baseline)")
print("  B0 = Mip off everywhere")
print("  B1 = +BAGS_MIP_RAMP (refine scale-3/2 only)")
print("  B2 = +BAGS_MIP_RAMP_ONLINE (online per-frame scale-3/2 too)")
print("  B3 = +BAGS_MIP_LAST_K=10 (full smart, handoff regularizer)")
print("  B4 = BAGS_MIP_LAST_K=10 only (handoff tail, no ramp)")
section("motion",  SCENES["motion"],  PAPER_M, CANON_M)
section("defocus", SCENES["defocus"], PAPER_D, CANON_D)

"""Phase 10a aggregator: 4-variant table per scene + means + Δs."""
import json, os

ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
OUT = f"{ROOT}/output_phase10a"
PAPER_M_FULL = 29.49
PAPER_D_FULL = 27.45

SCENES = {
    "motion":  ["blurbasket", "blurgirl", "blurparterre"],
    "defocus": ["defocuscups", "defocussausage", "defocusseal"],
}
VARIANTS = ["A0", "A1", "A2", "A3"]
STAGES = ["before_refine", "after_refine"]

def br(p):
    if not os.path.exists(p): return {}
    try: return json.load(open(p))
    except Exception: return {}
def f(x):  return f"{x:6.2f}" if isinstance(x,(int,float)) else "  --  "
def f4(x): return f"{x:6.4f}" if isinstance(x,(int,float)) else "  --  "
def s(x):  return f"{x:+5.2f}" if isinstance(x,(int,float)) else " --  "

def load(v, ds, scene, stage):
    p = f"{OUT}/{v}/{ds}_{scene}/{scene}/psnr/{stage}/final_result.json"
    d = br(p)
    return d.get("mean_psnr_sharp_frames_only"), d.get("mean_lpips_sharp_frames_only")

def section(ds, scenes, paper):
    print(f"\n=== {ds.upper()} — sharp_psnr (Deblur-NeRF hold=7) ===")
    header = f"{'scene':>16s} | " + " | ".join(f"{v+'_bef':>7s} {v+'_aft':>7s}" for v in VARIANTS)
    print(header); print("-"*len(header))
    sums = {(v, st): [] for v in VARIANTS for st in STAGES}
    for sc in scenes:
        row = [f"{sc:>16s}"]
        for v in VARIANTS:
            b_p, _ = load(v, ds, sc, "before_refine")
            a_p, _ = load(v, ds, sc, "after_refine")
            row.append(f"{f(b_p)} {f(a_p)}")
            if isinstance(b_p,(int,float)): sums[(v,"before_refine")].append(b_p)
            if isinstance(a_p,(int,float)): sums[(v,"after_refine")].append(a_p)
        print(" | ".join(row))
    print("-"*len(header))
    means_row = [f"{'mean':>16s}"]
    means = {}
    for v in VARIANTS:
        bm = sum(sums[(v,"before_refine")])/len(sums[(v,"before_refine")]) if sums[(v,"before_refine")] else None
        am = sum(sums[(v,"after_refine")])/len(sums[(v,"after_refine")]) if sums[(v,"after_refine")] else None
        means[(v,"before_refine")] = bm; means[(v,"after_refine")] = am
        means_row.append(f"{f(bm)} {f(am)}")
    print(" | ".join(means_row))
    print(f"  n per cell:  {{ '_'.join(f'{v}={len(sums[(v,\"before_refine\")])}/{len(sums[(v,\"after_refine\")])}' for v in VARIANTS) }}")
    # paper deltas (after_refine only)
    print(f"\n  paper full: {paper}")
    for v in VARIANTS:
        am = means[(v,"after_refine")]
        print(f"  {v} after_refine: {f(am)}  Δpaper={s(am-paper) if isinstance(am,(int,float)) else '  --'}")
    # cumulative gains
    a0 = means[("A0","after_refine")]
    print(f"\n  cumulative after_refine gain vs A0:")
    for v in VARIANTS:
        am = means[(v,"after_refine")]
        if isinstance(am,(int,float)) and isinstance(a0,(int,float)):
            print(f"    {v} − A0 = {s(am-a0)}")
        else:
            print(f"    {v} − A0 = (missing)")

print("Phase 10a — revert sequence on libA-AA tree")
print("  A0  baseline           (no env flags)")
print("  A1  + UNBLUR_RENDERER_REVERT=1 + BAGS_REFINE_DENSIFY=0")
print("  A2  + BAGS_REFINE_LOSS_REVERT=1")
print("  A3  + composite_blur:True")
section("motion",  SCENES["motion"],  PAPER_M_FULL)
section("defocus", SCENES["defocus"], PAPER_D_FULL)

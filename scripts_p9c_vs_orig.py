"""Phase 9c vs ORIGINAL (libA-AA online + libA-AA refine) side-by-side.

ORIG_bef  = output_overnight/{ds}_{s}_online/{s}/psnr/before_refine
ORIG_aft  = output_overnight/{ds}_{s}_online/{s}/psnr/after_refine        (libA-AA refine)
P7g_canon = output_overnight/{ds}_{s}_canon/{s}/psnr/after_refine         (canon-BAGS refine on libA-AA online ckpt)
P9_A      = output_phase9_canon_online/{s}/{s}/psnr/before_refine         (canon online stop)
P9_B      = output_phase9_canon_offline/{s}/{s}/psnr/after_refine         (canon online + canon-BAGS refine)  [libA-AA tree]
P9c_C     = motion: output_phase9c_canon_refine_sw2/{s}/{s}/psnr/after_refine  (canon online + canon Unblur refine, sw=2)
            defocus: output_phase9_canon_online/{s}/{s}/psnr/after_refine (mtime gate)
"""
import json, os
from datetime import datetime

CANON = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM"
LIB   = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
P9C_CUTOFF = datetime(2026, 5, 27, 8, 30)

PAPER_M_WOR  = (28.22, 0.1053)
PAPER_M_FULL = (29.49, 0.0728)
PAPER_D_FULL = (27.45, None)

MOTION = ["blurball","blurbasket","blurbuick","blurcoffee","blurdecoration",
          "blurgirl","blurheron","blurparterre","blurpuppet","blurstair"]
DEFOCUS = ["defocusbush","defocuscake","defocuscaps","defocuscisco",
           "defocuscoral","defocuscupcake","defocuscups","defocusdaisy",
           "defocussausage","defocusseal","defocustools"]

def br(p):
    if not os.path.exists(p): return {}
    try: return json.load(open(p))
    except Exception: return {}

def F(x):  return f"{x:6.2f}" if isinstance(x,(int,float)) else "  --  "
def F4(x): return f"{x:6.4f}" if isinstance(x,(int,float)) else "  --  "
def S(x):  return f"{x:+5.2f}" if isinstance(x,(int,float)) else " -- "

def sharp(d): return d.get("mean_psnr_sharp_frames_only")
def lpips(d): return d.get("mean_lpips_sharp_frames_only")

def fresh_p9c(p):
    if not os.path.exists(p): return {}
    if datetime.fromtimestamp(os.path.getmtime(p)) < P9C_CUTOFF: return {}
    return br(p)

def load_scene(ds, s):
    ob = br(f"{LIB}/output_overnight/{ds}_{s}_online/{s}/psnr/before_refine/final_result.json")
    oa = br(f"{LIB}/output_overnight/{ds}_{s}_online/{s}/psnr/after_refine/final_result.json")
    p7g = br(f"{LIB}/output_overnight/{ds}_{s}_canon/{s}/psnr/after_refine/final_result.json")
    p9a = br(f"{CANON}/output_phase9_canon_online/{s}/{s}/psnr/before_refine/final_result.json")
    p9b = br(f"{LIB}/output_phase9_canon_offline/{s}/{s}/psnr/after_refine/final_result.json")
    if ds == "motion":
        p9c = br(f"{CANON}/output_phase9c_canon_refine_sw2/{s}/{s}/psnr/after_refine/final_result.json")
    else:
        p9c = fresh_p9c(f"{CANON}/output_phase9_canon_online/{s}/{s}/psnr/after_refine/final_result.json")
    return ob, oa, p7g, p9a, p9b, p9c

def table(ds, scenes):
    print(f"\n=== {ds.upper()} — sharp_psnr (Deblur-NeRF hold=7) ===")
    h = f"{'scene':>16s} | {'O_bef':>6s} {'O_aft':>6s} | {'P7g':>6s} | {'P9A':>6s} {'P9B':>6s} {'P9C':>6s} | {'P9A-O_bef':>9s} {'P9B-P7g':>8s} {'P9C-O_aft':>9s}"
    print(h); print("-"*len(h))
    sums = {k: [] for k in "ob oa p7g p9a p9b p9c".split()}
    for s in scenes:
        ob, oa, p7g, p9a, p9b, p9c = load_scene(ds, s)
        vob, voa = sharp(ob), sharp(oa)
        v7g = sharp(p7g)
        v9a, v9b, v9c = sharp(p9a), sharp(p9b), sharp(p9c)
        d_a  = v9a - vob if isinstance(v9a,(int,float)) and isinstance(vob,(int,float)) else None
        d_b  = v9b - v7g if isinstance(v9b,(int,float)) and isinstance(v7g,(int,float)) else None
        d_c  = v9c - voa if isinstance(v9c,(int,float)) and isinstance(voa,(int,float)) else None
        print(f"{s:>16s} | {F(vob)} {F(voa)} | {F(v7g)} | {F(v9a)} {F(v9b)} {F(v9c)} | {S(d_a):>9s} {S(d_b):>8s} {S(d_c):>9s}")
        for k, v in zip("ob oa p7g p9a p9b p9c".split(), [vob,voa,v7g,v9a,v9b,v9c]):
            if isinstance(v,(int,float)): sums[k].append(v)
    def m(xs): return sum(xs)/len(xs) if xs else None
    means = {k: m(v) for k, v in sums.items()}
    print("-"*len(h))
    print(f"{'mean':>16s} | {F(means['ob'])} {F(means['oa'])} | {F(means['p7g'])} | {F(means['p9a'])} {F(means['p9b'])} {F(means['p9c'])} | n: ob={len(sums['ob'])} oa={len(sums['oa'])} p7g={len(sums['p7g'])} p9a={len(sums['p9a'])} p9b={len(sums['p9b'])} p9c={len(sums['p9c'])}")
    if ds == "motion":
        print(f"\n  paper Tab.1 motion : Ours-w/o-ref. {PAPER_M_WOR[0]}   Ours-full {PAPER_M_FULL[0]}")
        print(f"  Δ vs paper : O_bef {S(means['ob']-PAPER_M_WOR[0])}  O_aft {S(means['oa']-PAPER_M_FULL[0])}  P9A {S(means['p9a']-PAPER_M_WOR[0])}  P9B {S(means['p9b']-PAPER_M_FULL[0])}  P9C {S(means['p9c']-PAPER_M_FULL[0]) if isinstance(means['p9c'],(int,float)) else ' -- '}")
    else:
        print(f"\n  paper Tab.2 defocus: Ours-full {PAPER_D_FULL[0]}")
        print(f"  Δ vs paper : O_aft {S(means['oa']-PAPER_D_FULL[0]) if isinstance(means['oa'],(int,float)) else ' -- '}  P9B {S(means['p9b']-PAPER_D_FULL[0])}  P9C {S(means['p9c']-PAPER_D_FULL[0]) if isinstance(means['p9c'],(int,float)) else ' -- '}")

print("Columns:")
print("  O_bef = libA-AA online before_refine                (output_overnight/*_online .../before_refine)")
print("  O_aft = libA-AA online + libA-AA refine             (output_overnight/*_online .../after_refine)")
print("  P7g   = libA-AA online + canon-BAGS offline refine  (output_overnight/*_canon  .../after_refine)")
print("  P9A   = canon online before_refine                  (canon online stop, paper Ours-w/o-ref. baseline)")
print("  P9B   = canon online + canon-BAGS offline refine    (Phase 9 Stage B)")
print("  P9C   = canon online + canon Unblur refine          (Phase 9c, motion = sw=2 paper-faithful)")
table("motion",  MOTION)
table("defocus", DEFOCUS)

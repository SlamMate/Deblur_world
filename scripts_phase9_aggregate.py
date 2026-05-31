"""Phase 9 aggregator. Pulls Stage A (canonical Unblur-SLAM before_refine) +
Stage B (canon-BAGS offline after_refine) per scene and compares against paper
Tab.1 (motion: Ours-w/o-ref 28.22/0.1053, Ours 29.49/0.0728) and Tab.2
(defocus: Ours 27.45)."""
import json, os, glob, sys

CANON = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM"
LIB   = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
PAPER_M_WOR = (28.22, 0.1053)
PAPER_M_FULL = (29.49, 0.0728)
PAPER_D_FULL = (27.45, None)

MOTION_SCENES = ["blurball","blurbasket","blurbuick","blurcoffee","blurdecoration",
                 "blurgirl","blurheron","blurparterre","blurpuppet","blurstair"]
DEFOCUS_SCENES = ["defocusbush","defocuscake","defocuscaps","defocuscisco",
                  "defocuscoral","defocuscupcake","defocuscups","defocusdaisy",
                  "defocussausage","defocusseal","defocustools"]

def br(p):
    if not os.path.exists(p): return {}
    try: return json.load(open(p))
    except Exception: return {}

def f(x,n=3): return f"{x:.{n}f}" if isinstance(x,(int,float)) else "  --  "
def f4(x):    return f"{x:.4f}"   if isinstance(x,(int,float)) else "  --  "
def fs(x):    return f"{x:+.3f}"  if isinstance(x,(int,float)) else "  --  "

def collect(ds, scenes):
    print(f"\n== {ds.upper()} (sharp PSNR / LPIPS — Deblur-NeRF protocol) ==")
    print(f"{'scene':>16s} | {'Stage A (canon online)':^28s} | {'Stage B (canon-BAGS refined)':^32s} | {'B-A':>7s}")
    print(f"{'':16s} | {'PSNR':>8s}  {'LPIPS':>7s}  {'allPSNR':>9s} | {'PSNR':>8s}  {'LPIPS':>7s}  {'allPSNR':>9s} | {'ΔPSNR':>7s}")
    print("-"*108)
    rows = []
    for s in scenes:
        sa = br(f"{CANON}/output_phase9_canon_online/{s}/{s}/psnr/before_refine/final_result.json")
        sb = br(f"{LIB}/output_phase9_canon_offline/{s}/{s}/psnr/after_refine/final_result.json")
        a_sp, a_lp, a_ap = sa.get("mean_psnr_sharp_frames_only"), sa.get("mean_lpips_sharp_frames_only"), sa.get("mean_psnr")
        b_sp, b_lp, b_ap = sb.get("mean_psnr_sharp_frames_only"), sb.get("mean_lpips_sharp_frames_only"), sb.get("mean_psnr")
        d = b_sp - a_sp if isinstance(a_sp,(int,float)) and isinstance(b_sp,(int,float)) else None
        print(f"{s:>16s} | {f(a_sp):>8s}  {f4(a_lp):>7s}  {f(a_ap):>9s} | {f(b_sp):>8s}  {f4(b_lp):>7s}  {f(b_ap):>9s} | {fs(d):>7s}")
        rows.append((s, a_sp, a_lp, b_sp, b_lp))
    def avg(xs):
        xs = [x for x in xs if isinstance(x,(int,float))]
        return sum(xs)/len(xs) if xs else None
    a_sp_m = avg(r[1] for r in rows); a_lp_m = avg(r[2] for r in rows)
    b_sp_m = avg(r[3] for r in rows); b_lp_m = avg(r[4] for r in rows)
    n_a = sum(1 for r in rows if isinstance(r[1],(int,float)))
    n_b = sum(1 for r in rows if isinstance(r[3],(int,float)))
    print("-"*108)
    print(f"{'mean':>16s} | {f(a_sp_m):>8s}  {f4(a_lp_m):>7s}              | {f(b_sp_m):>8s}  {f4(b_lp_m):>7s}              | A:n={n_a}  B:n={n_b}")
    if ds == "motion":
        print(f"\n  paper Tab.1 motion : Ours-w/o-ref. {PAPER_M_WOR[0]}/{PAPER_M_WOR[1]}   Ours-full {PAPER_M_FULL[0]}/{PAPER_M_FULL[1]}")
        if isinstance(a_sp_m,(int,float)):
            print(f"  Stage A vs paper-w/o-ref.: ΔPSNR={a_sp_m-PAPER_M_WOR[0]:+.2f}  ΔLPIPS={a_lp_m-PAPER_M_WOR[1]:+.4f}")
        if isinstance(b_sp_m,(int,float)):
            print(f"  Stage B vs paper-full   : ΔPSNR={b_sp_m-PAPER_M_FULL[0]:+.2f}  ΔLPIPS={b_lp_m-PAPER_M_FULL[1]:+.4f}")
    else:
        print(f"\n  paper Tab.2 defocus: Ours-full {PAPER_D_FULL[0]}")
        if isinstance(b_sp_m,(int,float)):
            print(f"  Stage B vs paper-full   : ΔPSNR={b_sp_m-PAPER_D_FULL[0]:+.2f}")

collect("motion",  MOTION_SCENES)
collect("defocus", DEFOCUS_SCENES)

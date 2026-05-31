"""Phase 9c aggregator: 3-way table per scene.

Stage A = canonical Unblur-SLAM online, before_refine (= paper Ours-w/o-ref. row)
Stage B = canon-BAGS offline refine on the A ckpt (Phase 9 result)
Stage C = canonical Unblur-SLAM final_refine replayed on the A ckpt (Phase 9c)

CAVEAT: Phase 9 Stage A also writes a `psnr/after_refine/final_result.json` to
the SAME canon_online dir because slam.py's eval_rendering block is unconditional
relative to BAGS_SKIP_REFINE. Those "fake after_refine" files are byte-identical
to before_refine. The Phase 9c replay overwrites them with real canonical-refine
numbers. To distinguish, we check the file mtime against the Phase 9c sbatch
submission window (>= 2026-05-27 08:36).
"""
import json, os
from datetime import datetime

CANON = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM"
LIB   = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
PAPER_M_WOR  = (28.22, 0.1053)
PAPER_M_FULL = (29.49, 0.0728)
PAPER_D_FULL = (27.45, None)
P9C_CUTOFF   = datetime(2026, 5, 27, 8, 30)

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
    label_c = "C: canon refine (sw=2)" if ds == "motion" else "C: canon refine"
    print(f"\n== {ds.upper()} — sharp_psnr / sharp_lpips (Deblur-NeRF hold=7) ==")
    print(f"{'scene':>16s} | {'A: canon online':^17s} | {'B: canon-BAGS':^17s} | {label_c:^22s} | {'C-A':>7s} | {'C-B':>7s}")
    print(f"{'':16s} | {'PSNR':>7s} {'LPIPS':>8s} | {'PSNR':>7s} {'LPIPS':>8s} | {'PSNR':>9s} {'LPIPS':>10s} | {'ΔPSNR':>7s} | {'ΔPSNR':>7s}")
    print("-"*112)
    rows = []
    for s in scenes:
        pa = f"{CANON}/output_phase9_canon_online/{s}/{s}/psnr/before_refine/final_result.json"
        pb = f"{LIB}/output_phase9_canon_offline/{s}/{s}/psnr/after_refine/final_result.json"
        # Motion Stage C: paper-faithful sw=2 replay (new dir). Defocus Stage C:
        # same canon_online dir (defocus configs already at sw=2, no override
        # needed). Mtime gate on defocus distinguishes Phase 9c output from the
        # Phase 9 Stage A bogus duplicate.
        if ds == "motion":
            pc = f"{CANON}/output_phase9c_canon_refine_sw2/{s}/{s}/psnr/after_refine/final_result.json"
            sc = br(pc) if os.path.exists(pc) else {}
        else:
            pc = f"{CANON}/output_phase9_canon_online/{s}/{s}/psnr/after_refine/final_result.json"
            sc = {}
            if os.path.exists(pc):
                mtime = datetime.fromtimestamp(os.path.getmtime(pc))
                if mtime >= P9C_CUTOFF:
                    sc = br(pc)
        sa = br(pa); sb = br(pb)
        a_sp = sa.get("mean_psnr_sharp_frames_only"); a_lp = sa.get("mean_lpips_sharp_frames_only")
        b_sp = sb.get("mean_psnr_sharp_frames_only"); b_lp = sb.get("mean_lpips_sharp_frames_only")
        c_sp = sc.get("mean_psnr_sharp_frames_only"); c_lp = sc.get("mean_lpips_sharp_frames_only")
        ca = c_sp - a_sp if isinstance(a_sp,(int,float)) and isinstance(c_sp,(int,float)) else None
        cb = c_sp - b_sp if isinstance(b_sp,(int,float)) and isinstance(c_sp,(int,float)) else None
        print(f"{s:>16s} | {f(a_sp):>7s} {f4(a_lp):>8s} | {f(b_sp):>7s} {f4(b_lp):>8s} | {f(c_sp):>9s} {f4(c_lp):>10s} | {fs(ca):>7s} | {fs(cb):>7s}")
        rows.append((s, a_sp, a_lp, b_sp, b_lp, c_sp, c_lp))
    def avg(xs):
        xs = [x for x in xs if isinstance(x,(int,float))]
        return sum(xs)/len(xs) if xs else None
    a_sp_m=avg(r[1] for r in rows); a_lp_m=avg(r[2] for r in rows)
    b_sp_m=avg(r[3] for r in rows); b_lp_m=avg(r[4] for r in rows)
    c_sp_m=avg(r[5] for r in rows); c_lp_m=avg(r[6] for r in rows)
    n_a=sum(1 for r in rows if isinstance(r[1],(int,float)))
    n_b=sum(1 for r in rows if isinstance(r[3],(int,float)))
    n_c=sum(1 for r in rows if isinstance(r[5],(int,float)))
    print("-"*112)
    print(f"{'mean':>16s} | {f(a_sp_m):>7s} {f4(a_lp_m):>8s} | {f(b_sp_m):>7s} {f4(b_lp_m):>8s} | {f(c_sp_m):>9s} {f4(c_lp_m):>10s} | A:n={n_a} B:n={n_b} C:n={n_c}")
    if ds == "motion":
        print(f"\n  paper Tab.1 motion : Ours-w/o-ref. {PAPER_M_WOR[0]}/{PAPER_M_WOR[1]}   Ours-full {PAPER_M_FULL[0]}/{PAPER_M_FULL[1]}")
        if isinstance(a_sp_m,(int,float)):
            print(f"  A vs paper-w/o-ref. : ΔPSNR={a_sp_m-PAPER_M_WOR[0]:+.2f}  ΔLPIPS={a_lp_m-PAPER_M_WOR[1]:+.4f}")
        if isinstance(b_sp_m,(int,float)):
            print(f"  B vs paper-full     : ΔPSNR={b_sp_m-PAPER_M_FULL[0]:+.2f}  ΔLPIPS={b_lp_m-PAPER_M_FULL[1]:+.4f}")
        if isinstance(c_sp_m,(int,float)):
            print(f"  C vs paper-full     : ΔPSNR={c_sp_m-PAPER_M_FULL[0]:+.2f}  ΔLPIPS={c_lp_m-PAPER_M_FULL[1]:+.4f}")
    else:
        print(f"\n  paper Tab.2 defocus: Ours-full {PAPER_D_FULL[0]}")
        if isinstance(b_sp_m,(int,float)):
            print(f"  B vs paper-full     : ΔPSNR={b_sp_m-PAPER_D_FULL[0]:+.2f}")
        if isinstance(c_sp_m,(int,float)):
            print(f"  C vs paper-full     : ΔPSNR={c_sp_m-PAPER_D_FULL[0]:+.2f}")

collect("motion",  MOTION_SCENES)
collect("defocus", DEFOCUS_SCENES)

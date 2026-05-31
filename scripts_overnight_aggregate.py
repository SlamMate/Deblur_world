"""Pull PSNR + LPIPS per overnight scene + compare against paper baselines."""
import json, os, glob, sys
ROOT = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
# Paper baselines from author-kit-CVPR2026 sec/4_experiments.tex Tab.1 (motion)
# + Tab.2 (defocus). "Ours" = full Unblur-SLAM (online + refine);
# "Ours w/o ref." = online stage only.
PAPER_MOTION_OURS_PSNR  = 29.49;  PAPER_MOTION_OURS_LPIPS  = 0.0728
PAPER_MOTION_WOR_PSNR   = 28.22;  PAPER_MOTION_WOR_LPIPS   = 0.1053
PAPER_DEFOCUS_OURS_PSNR = 27.45
# legacy aliases used in trailing prints
PAPER_MOTION_PSNR = PAPER_MOTION_OURS_PSNR
PAPER_DEFOCUS_PSNR = PAPER_DEFOCUS_OURS_PSNR
PAPER_MOTION_LPIPS = PAPER_MOTION_OURS_LPIPS

def load(p):
    if not os.path.exists(p): return None
    try: return json.load(open(p))
    except Exception: return None

def get(d, key, default=None):
    return d.get(key, default) if d else default

def fmt(v, n=3): return f"{v:.{n}f}" if isinstance(v, (int, float)) else "--"

rows = []
for ds in ("motion", "defocus", "replica", "tum"):
    online_root = f"{ROOT}/output_overnight"
    canon_root  = f"{ROOT}/output_overnight"
    for d in sorted(glob.glob(f"{online_root}/{ds}_*_online")):
        scene = os.path.basename(d).replace(f"{ds}_", "").replace("_online", "")
        our_p = glob.glob(f"{d}/*/psnr/after_refine/final_result.json")
        can_p = glob.glob(f"{canon_root}/{ds}_{scene}_canon/*/psnr/after_refine/final_result.json")
        ours = load(our_p[0]) if our_p else None
        canon = load(can_p[0]) if can_p else None
        rows.append((ds, scene, ours, canon))

# Also include blurbasket which lives in output_ckpt_smoke_AB + output_bags_native_canon
rows.append(("motion", "blurbasket",
             load(f"{ROOT}/output_ckpt_smoke_AB/normal/blurbasket/psnr/after_refine/final_result.json"),
             load(f"{ROOT}/output_bags_native_canon/blurbasket/blurbasket/psnr/after_refine/final_result.json")))

# blurball/blurgirl from Phase 7f
for s in ("blurball", "blurgirl"):
    o = load(f"{ROOT}/output_ckpt_smoke_AB/normal_{s}/{s}/psnr/after_refine/final_result.json")
    c = load(f"{ROOT}/output_bags_native_canon_{s}/{s}/{s}/psnr/after_refine/final_result.json")
    rows.append(("motion", s, o, c))

print(f"\n{'ds':>8s} {'scene':>20s} | {'ours_all':>9s} {'ours_sharp':>10s} {'ours_lpips':>11s} | {'canon_all':>10s} {'canon_sharp':>11s} {'canon_lpips':>12s} | {'Δsharp':>7s}")
print("-"*120)
n_done = 0
sums = {"ours_sharp": [], "canon_sharp": [], "ours_lpips": [], "canon_lpips": []}
for ds, scene, ours, canon in sorted(rows):
    if ours is None and canon is None: continue
    oa = get(ours, "mean_psnr")
    os_ = get(ours, "mean_psnr_sharp_frames_only")
    olp = get(ours, "mean_lpips_sharp_frames_only")
    ca = get(canon, "mean_psnr")
    cs = get(canon, "mean_psnr_sharp_frames_only")
    clp = get(canon, "mean_lpips_sharp_frames_only")
    delta = cs - os_ if (cs is not None and os_ is not None) else None
    print(f"{ds:>8s} {scene:>20s} | {fmt(oa,3):>9s} {fmt(os_,3):>10s} {fmt(olp,4):>11s} | {fmt(ca,3):>10s} {fmt(cs,3):>11s} {fmt(clp,4):>12s} | {fmt(delta,2):>7s}")
    if ours is not None and canon is not None:
        n_done += 1
        if os_ is not None: sums["ours_sharp"].append(os_)
        if cs is not None: sums["canon_sharp"].append(cs)
        if olp is not None: sums["ours_lpips"].append(olp)
        if clp is not None: sums["canon_lpips"].append(clp)
def avg(xs): return sum(xs)/len(xs) if xs else float('nan')
print("-"*120)
print(f"  done scenes (both ours+canon): {n_done}/29")
print(f"  mean ours  sharp_psnr={avg(sums['ours_sharp']):.3f}  lpips={avg(sums['ours_lpips']):.4f}")
print(f"  mean canon sharp_psnr={avg(sums['canon_sharp']):.3f}  lpips={avg(sums['canon_lpips']):.4f}")
# Per-dataset means + delta-vs-paper (canon vs paper figure):
per_ds = {}
for ds, scene, ours, canon in rows:
    if ours is None or canon is None: continue
    os_ = get(ours, "mean_psnr_sharp_frames_only")
    cs  = get(canon, "mean_psnr_sharp_frames_only")
    olp = get(ours, "mean_lpips_sharp_frames_only")
    clp = get(canon, "mean_lpips_sharp_frames_only")
    per_ds.setdefault(ds, {"o":[], "c":[], "olp":[], "clp":[]})
    if os_ is not None: per_ds[ds]["o"].append(os_)
    if cs  is not None: per_ds[ds]["c"].append(cs)
    if olp is not None: per_ds[ds]["olp"].append(olp)
    if clp is not None: per_ds[ds]["clp"].append(clp)
paper = {"motion": PAPER_MOTION_OURS_PSNR, "defocus": PAPER_DEFOCUS_OURS_PSNR}
print()
print(f"  per-dataset means (sharp PSNR):")
for ds in ("motion","defocus","replica","tum"):
    if ds not in per_ds: continue
    om = avg(per_ds[ds]["o"]);  cm = avg(per_ds[ds]["c"])
    olm = avg(per_ds[ds]["olp"]); clm = avg(per_ds[ds]["clp"])
    n = len(per_ds[ds]["c"])
    p = paper.get(ds)
    extra = ""
    if p is not None:
        extra = f"  | paper-Ours={p:.2f}  canon-Δ={cm-p:+.2f}  ours-Δ={om-p:+.2f}"
    print(f"    {ds:>8s} ({n:2d} scenes): ours={om:.3f}/{olm:.4f}  canon={cm:.3f}/{clm:.4f}  Δ={cm-om:+.2f}{extra}")
# Also pull before_refine row to compare against paper's "Ours w/o ref."
import glob as _g
br_psnr, br_lp = [], []
for d in _g.glob(f"{ROOT}/output_overnight/motion_*_online"):
    p = _g.glob(f"{d}/*/psnr/before_refine/final_result.json")
    if not p: continue
    try:
        r = json.load(open(p[0]))
        if r.get("mean_psnr_sharp_frames_only") is not None: br_psnr.append(r["mean_psnr_sharp_frames_only"])
        if r.get("mean_lpips_sharp_frames_only") is not None: br_lp.append(r["mean_lpips_sharp_frames_only"])
    except Exception: pass
for s in ("blurbasket", "blurball", "blurgirl"):
    for path in (
        f"{ROOT}/output_ckpt_smoke_AB/normal/{s}/psnr/before_refine/final_result.json",
        f"{ROOT}/output_ckpt_smoke_AB/normal_{s}/{s}/psnr/before_refine/final_result.json",
    ):
        if os.path.exists(path):
            try:
                r = json.load(open(path))
                if r.get("mean_psnr_sharp_frames_only") is not None: br_psnr.append(r["mean_psnr_sharp_frames_only"])
                if r.get("mean_lpips_sharp_frames_only") is not None: br_lp.append(r["mean_lpips_sharp_frames_only"])
            except Exception: pass
if br_psnr:
    print()
    print(f"  motion before_refine ({len(br_psnr):2d} scenes): "
          f"sharp_psnr={avg(br_psnr):.3f}  lpips={avg(br_lp):.4f}  "
          f"| paper-Ours-w/o-ref={PAPER_MOTION_WOR_PSNR}/{PAPER_MOTION_WOR_LPIPS}  "
          f"Δ={avg(br_psnr)-PAPER_MOTION_WOR_PSNR:+.2f}/{avg(br_lp)-PAPER_MOTION_WOR_LPIPS:+.4f}")
print(f"  paper motion : Ours-w/o-ref={PAPER_MOTION_WOR_PSNR}/{PAPER_MOTION_WOR_LPIPS}  Ours={PAPER_MOTION_OURS_PSNR}/{PAPER_MOTION_OURS_LPIPS}")
print(f"  paper defocus: Ours={PAPER_DEFOCUS_OURS_PSNR}")

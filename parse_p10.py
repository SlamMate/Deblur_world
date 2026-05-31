import json, os, sys

BASE = "/ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM-libA-AA"
SCENES = {"motion": ["blurbasket", "blurgirl", "blurparterre"],
          "defocus": ["defocuscups", "defocussausage", "defocusseal"]}

def load(p):
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception:
        return None

def fv(x):
    return f"{x:6.3f}" if isinstance(x, (int, float)) else "  --  "

def report(label, tmpl):
    out = [f"=== {label} ==="]
    mvals, dvals = [], []
    for ds, scenes in SCENES.items():
        for sc in scenes:
            pdir = tmpl.format(ds=ds, sc=sc)
            bef = load(f"{pdir}/before_refine/final_result.json")
            aft = load(f"{pdir}/after_refine/final_result.json")
            bv = bef.get("mean_psnr_sharp_frames_only") if bef else None
            av = aft.get("mean_psnr_sharp_frames_only") if aft else None
            if isinstance(av, (int, float)):
                (mvals if ds == "motion" else dvals).append(av)
            out.append(f"  {ds:8s} {sc:14s}  before={fv(bv)}  after={fv(av)}")
    if mvals:
        out.append(f"  >> motion  after mean = {sum(mvals)/len(mvals):.3f}  (n={len(mvals)})")
    if dvals:
        out.append(f"  >> defocus after mean = {sum(dvals)/len(dvals):.3f}  (n={len(dvals)})")
    return "\n".join(out)

blocks = [
    ("10c B5  online",       BASE + "/output_phase10c/B5/{ds}_{sc}/{sc}/psnr"),
    ("10c B5c canon-refine", BASE + "/output_phase10c/B5c/{ds}_{sc}/{sc}/psnr"),
    ("10d C0  online",       BASE + "/output_phase10d/C0/{ds}_{sc}/{sc}/psnr"),
    ("10d C1  online",       BASE + "/output_phase10d/C1/{ds}_{sc}/{sc}/psnr"),
    ("10d C0c canon-refine", BASE + "/output_phase10d/C0c/{ds}_{sc}/{sc}/psnr"),
    ("10d C1c canon-refine", BASE + "/output_phase10d/C1c/{ds}_{sc}/{sc}/psnr"),
]
print("\n\n".join(report(l, t) for l, t in blocks))
print("\n--- Reference: Phase 9c canonical = motion 29.39 / defocus 28.07 ; paper = 29.49 / 27.45 ---")

"""Replay-only final_refine + after_refine eval from a saved checkpoint.

Bypasses the entire online phase: load the before_refine checkpoint produced by
a previous full run (via BAGS_CKPT_SAVE=<path>), construct a fresh Mapper,
deserialize all state into it, then run final_refine and write after_refine
eval results. ~5-min iterations across refine variants instead of ~30-min.

Usage:
    python replay_refine.py <config.yaml> <ckpt.pt> [--iters N]

Refine-variant flags (env vars read inside Mapper / blur_model) still apply:
    BAGS_REFINE_DENSIFY=0       # disable refine-time densify_and_prune + reset
    UNBLUR_AA_MIN_PX=0.5        # AA min footprint floor
    BAGS_LAMBDA_DEPTH=...       # mono-depth aux weight (or edit Mapper class)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from thirdparty.glorie_slam import config
from src.slam import SLAM
from src.mapper import Mapper
from src.utils.datasets import get_dataset
from src.utils.refine_checkpoint import load_checkpoint
from src.utils.eval_utils import eval_rendering
from src.utils.common import setup_seed
from evo.core.trajectory import PosePath3D
from evo.core import lie_algebra as lie


def gen_pose_matrix(R, T):
    pose = np.eye(4)
    pose[0:3, 0:3] = R.detach().cpu().numpy()
    pose[0:3, 3] = T.detach().cpu().numpy()
    return pose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=str)
    ap.add_argument("ckpt", type=str, help="before_refine .pt produced by BAGS_CKPT_SAVE")
    ap.add_argument("--iters", type=int, default=None,
                    help="override final_refine iters (default: cfg value)")
    args = ap.parse_args()

    cfg = config.load_config(args.config, "./configs/unblur_slam.yaml")
    setup_seed(cfg["setup_seed"])

    save_dir = f"{cfg['data']['output']}/{cfg['scene']}"
    os.makedirs(save_dir, exist_ok=True)

    print(f"[replay] scene={cfg['scene']}  output={save_dir}")
    print(f"[replay] ckpt={args.ckpt}")
    print(f"[replay] BAGS_REFINE_DENSIFY={os.environ.get('BAGS_REFINE_DENSIFY','1')}  "
          f"UNBLUR_AA_MIN_PX={os.environ.get('UNBLUR_AA_MIN_PX','<unset>')}")

    dataset = get_dataset(cfg)
    slam = SLAM(cfg, dataset)
    # slam.run() normally sets these; final_refine touches them when writing
    # runtime_stats. In replay-only mode we never call run(), so seed them
    # here so final_refine doesn't AttributeError.
    slam.start_time_total = time.time()
    slam.start_time_online = time.time()
    # Manually construct mapper — bypasses the tracking/mapping mp processes.
    # __init__ requires a `pipe` arg but only stashes it on self; None is fine
    # since we don't trigger any inter-process comm path.
    mapper = Mapper(slam, pipe=None)
    slam.mapper = mapper

    t0 = time.time()
    traj_align = load_checkpoint(mapper, args.ckpt)
    print(f"[replay] checkpoint loaded in {time.time()-t0:.1f}s")

    iters = args.iters if args.iters is not None else cfg["mapping"]["final_refine_iters"]
    print(f"[replay] final_refine iters={iters}")
    t0 = time.time()
    mapper.final_refine(iters=iters)
    print(f"[replay] final_refine done in {(time.time()-t0)/60:.1f} min")

    # after_refine eval — clone of slam.terminate()'s after_refine block.
    r_a = traj_align.get("r_a")
    t_a = traj_align.get("t_a")
    global_scale = traj_align.get("global_scale", 1.0)

    traj_est_aligned = []
    cams = mapper.cameras
    for kf_idx in mapper.video_idxs:
        traj_est_aligned.append(
            np.linalg.inv(gen_pose_matrix(cams[kf_idx].R, cams[kf_idx].T)))

    if cfg["dataset"] == "exblurf_motion":
        global_scale = 1.0
        eval_rendering(
            mapper, save_dir,
            iteration="after_refine", monocular=True,
            mesh=cfg["meshing"]["mesh"],
            traj_est_aligned=None,
            global_scale=global_scale,
            scene=cfg["scene"],
            eval_mesh=False,
            gt_mesh_path=cfg["meshing"]["gt_mesh_path"],
        )
    else:
        if r_a is None or t_a is None:
            raise RuntimeError(
                "ckpt is missing traj alignment (r_a/t_a) — re-run save with a "
                "non-exblurf_motion dataset, or load via traj eval here.")
        traj_est_aligned = PosePath3D(poses_se3=traj_est_aligned)
        traj_est_aligned.scale(global_scale)
        traj_est_aligned.transform(lie.se3(r_a, t_a))
        eval_rendering(
            mapper, save_dir,
            iteration="after_refine", monocular=True,
            mesh=cfg["meshing"]["mesh"],
            traj_est_aligned=list(traj_est_aligned.poses_se3),
            global_scale=global_scale,
            scene=cfg["scene"],
            eval_mesh=False,
            gt_mesh_path=cfg["meshing"]["gt_mesh_path"],
        )

    res_path = f"{save_dir}/psnr/after_refine/final_result.json"
    if os.path.exists(res_path):
        with open(res_path) as f:
            r = json.load(f)
        print(f"[replay] after_refine mean_psnr = {r.get('mean_psnr', -1):.3f}  "
              f"(saved -> {res_path})")
    else:
        print(f"[replay] WARNING: expected {res_path} not produced")


if __name__ == "__main__":
    main()
    # SLAM constructor spawns mp workers that don't terminate cleanly when we
    # bypass slam.run(). Force-exit so the surrounding sbatch loop can move on
    # instead of hanging on join() forever (observed: Phase C of job 173183
    # stalled 40+ min after Phase B finished — same root cause).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

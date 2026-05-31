"""Replay-only canonical BAGS train.py from our before_refine.pt ckpt.

Differences from upstream BAGS train.py:
  * Single resolution (scale=1.0) throughout — our ckpt's BPN is sized for the
    online phase's image dims; the BAGS multi-res ramp (scale 4→2→1) only makes
    sense from cold-start. We seed warm.
  * No blur-kernel composite branch. Loss = L1+SSIM(render, GT) where GT is the
    EVSSM-deblurred KF image already cached in our ckpt's cam.original_image.
    The BAGS blur kernel exists only to model the camera's PSF when supervising
    against a *blurry* GT; with a deblurred GT it would learn identity at best.
  * compute_3D_filter is called at iter 0 and after every densify (canonical
    cadence — matches train.py lines 117 + 328 + 336).
  * Optimizer state is fresh (skip our Adam momentum restore) so the BAGS lr
    schedule starts unbiased.
  * Eval is handed to our src/utils/eval_utils.eval_rendering for apples-to-
    apples PSNR vs every other number in the project.

Usage:
  python run_bags_native_offline.py <config.yaml> <ckpt.pt> [--iters N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _REPO)
# canonical BAGS code mixes prefixed (`thirdparty.BAGS.*`) and naked (`scene.*`,
# `utils.*`) imports — putting BAGS root on sys.path resolves the naked ones.
sys.path.insert(0, os.path.join(_REPO, "thirdparty", "BAGS"))

from random import randint
from argparse import Namespace

from thirdparty.glorie_slam import config
from thirdparty.BAGS.arguments import ModelParams, OptimizationParams, PipelineParams
# Use OUR gaussian_renderer (matches the installed LIB A AA+w-pose rasterizer's
# Settings contract: projmatrix_raw + antialiasing, not kernel_size + subpixel_offset
# that canonical BAGS's renderer expects). Both renderers call
# get_scaling_with_3D_filter / get_opacity_with_3D_filter on the GaussianModel,
# so the mip-splat filter_3D contract is preserved either way.
from thirdparty.gaussian_splatting.gaussian_renderer import render as gs_render
from thirdparty.BAGS.utils.loss_utils import l1_loss, ssim
from thirdparty.BAGS.utils.image_utils import psnr as bags_psnr

from src.slam import SLAM
from src.mapper import Mapper
from src.utils.datasets import get_dataset
from src.utils.eval_utils import eval_rendering
from src.utils.common import setup_seed
from evo.core.trajectory import PosePath3D
from evo.core import lie_algebra as lie

from bags_native_offline.adapter import (
    restore_bags_gaussians,
    build_bags_cameras,
    compute_extent,
    sniff_bpn_sizing,
)
from bags_native_offline.stub_scene import StubScene


def gen_pose_matrix(R, T):
    pose = np.eye(4)
    pose[0:3, 0:3] = R.detach().cpu().numpy() if torch.is_tensor(R) else R
    pose[0:3, 3] = T.detach().cpu().numpy() if torch.is_tensor(T) else T
    return pose


def build_bags_args():
    """Materialize default BAGS ModelParams/OptimizationParams/PipelineParams."""
    from argparse import ArgumentParser
    p = ArgumentParser()
    lp, op, pp = ModelParams(p), OptimizationParams(p), PipelineParams(p)
    a = p.parse_args([])
    # Required for AA / mip-splat path
    a.kernel_size = float(getattr(a, "kernel_size", 0.1))
    return a


def _get_emb(sin_inp):
    emb = torch.stack((sin_inp.sin(), sin_inp.cos()), dim=-1)
    return torch.flatten(emb, -2, -1)


def get_2d_emb(batch_size, x, y, out_ch, device):
    """2D positional encoding for BPN input, copied from
    thirdparty/BAGS/train.py:60. Output shape: (B, x, y, 2*out_ch_aligned)."""
    out_ch = int(np.ceil(out_ch / 4) * 2)
    inv_freq = 1.0 / (10000 ** (torch.arange(0, out_ch, 2).float() / out_ch))
    pos_x = torch.arange(x, device=device).type(inv_freq.type()) * 2 * np.pi / x
    pos_y = torch.arange(y, device=device).type(inv_freq.type()) * 2 * np.pi / y
    sin_inp_x = torch.einsum("i,j->ij", pos_x, inv_freq)
    sin_inp_y = torch.einsum("i,j->ij", pos_y, inv_freq)
    emb_x = _get_emb(sin_inp_x).unsqueeze(1)
    emb_y = _get_emb(sin_inp_y)
    emb = torch.zeros((x, y, out_ch * 2), device=device)
    emb[:, :, :out_ch]       = emb_x
    emb[:, :, out_ch:2*out_ch] = emb_y
    return emb[None, :, :, :].repeat(batch_size, 1, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=str)
    ap.add_argument("ckpt", type=str)
    ap.add_argument("--iters", type=int, default=26000,
                    help="total iterations for canonical BAGS train loop")
    ap.add_argument("--densify_until", type=int, default=15000)
    ap.add_argument("--opacity_reset_interval", type=int, default=3000)
    ap.add_argument("--no_densify", action="store_true",
                    help="Skip BAGS densify_and_prune + opacity_reset. Warm-start from "
                         "530k well-fit gaussians + canonical BAGS opacity_reset produces "
                         "degenerate splats that crash the AA rasterizer (observed: "
                         "job 173240 iter ~3500). Turning this off isolates the lr + "
                         "loss contribution.")
    ap.add_argument("--lr_scale", type=float, default=1.0,
                    help="Multiply position_lr_init and position_lr_final by this. "
                         "Default 1.0 = canonical BAGS lr. Use 0.1 to dampen warm-start "
                         "shocks.")
    ap.add_argument("--lambda_depth", type=float, default=0.0,
                    help="Weight for L1 depth aux: lambda_depth * |rendered_depth - "
                         "cam.gt_depth|. cam.gt_depth is the SLAM-estimated up-projected "
                         "depth our refine uses. Set 0 to disable (default).")
    ap.add_argument("--eval_iters", type=str, default="",
                    help="Comma-separated iteration counts at which to snapshot "
                         "gaussians and run eval_rendering (in addition to final). "
                         "Output dirs: {save_dir}/psnr/after_refine_{N}/. "
                         "Example: 5000,10000,15000,20000")
    ap.add_argument("--use_blur_kernel", action="store_true",
                    help="Restore BPN (mlp_rgb_ss/ms) weights from ckpt AND enable "
                         "canonical BAGS blur-kernel composite in the loss: "
                         "loss = L1+SSIM(mask*kernel(render) + (1-mask)*render, gt). "
                         "Single-scale ss branch only (matches our online phase's "
                         "ks_ss=3 convergence). cam_idx for BPN lookup uses "
                         "viewpoint_cam.uid (stable 0..N-1 index by sorted kf) — NOT "
                         "the canonical-BAGS stack position which drifts when we pop.")
    ap.add_argument("--sharp_weight", type=float, default=1.0,
                    help="Loss weight for sharp eval frames (cam.is_blurry=False). "
                         "Blurry frames keep weight 1.0. Mirrors our refine's "
                         "sharp_loss_weight_value (default 2.0 in our pipeline; "
                         "1.0 here = no up-weighting). Use to make BAGS apples-to-"
                         "apples with our refine when reporting sharp-only PSNR.")
    ap.add_argument("--train_exposure", action="store_true",
                    help="Make per-camera exposure_a/exposure_b trainable "
                         "(lr=0.001, mirrors our refine src/mapper.py:1557). "
                         "Default: detach (use online-phase exposure as-is). "
                         "Trainable when BAGS's offline optimizer should fine-tune "
                         "per-frame exposure alongside the gaussians.")
    args = ap.parse_args()

    cfg = config.load_config(args.config, "./configs/unblur_slam.yaml")
    setup_seed(cfg["setup_seed"])

    save_dir = f"{cfg['data']['output']}/{cfg['scene']}"
    os.makedirs(save_dir, exist_ok=True)
    print(f"[bags_offline] scene={cfg['scene']}  output={save_dir}")
    print(f"[bags_offline] ckpt={args.ckpt}  iters={args.iters}")

    # Build our SLAM scaffolding (only to get datasets + cameras + mapper
    # bookkeeping; we never call slam.run).
    dataset = get_dataset(cfg)
    slam = SLAM(cfg, dataset)
    slam.start_time_total = time.time()
    slam.start_time_online = time.time()
    our_mapper = Mapper(slam, pipe=None)
    slam.mapper = our_mapper

    # Pull state out of our ckpt; we only need the gaussians + cameras for the
    # BAGS loop, but we restore the full mapper too so our eval_rendering has
    # everything it expects (kf indices, depths, traj-alignment).
    from src.utils.refine_checkpoint import load_checkpoint
    t0 = time.time()
    traj_align = load_checkpoint(our_mapper, args.ckpt)
    print(f"[bags_offline] our ckpt loaded in {time.time()-t0:.1f}s "
          f"({len(our_mapper.cameras)} cameras)")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    gck = ckpt["gaussians"]

    # ----- canonical BAGS args (defaults from arguments/__init__.py) -----
    bags_opt = build_bags_args()
    bags_opt.iterations = args.iters
    if args.no_densify:
        bags_opt.densify_until_iter = 0
        bags_opt.opacity_reset_interval = args.iters + 1
    else:
        bags_opt.densify_until_iter = args.densify_until
        bags_opt.opacity_reset_interval = args.opacity_reset_interval
    bags_opt.position_lr_max_steps = args.iters
    bags_opt.position_lr_init  = bags_opt.position_lr_init  * args.lr_scale
    bags_opt.position_lr_final = bags_opt.position_lr_final * args.lr_scale
    # Canonical BAGS opacity_lr=0.05 / feature_lr=0.0025 / scaling_lr=0.005 /
    # rotation_lr=0.001 are calibrated for cold-start sparse colmap init. On
    # our warm 530k well-fit state, opacity_lr=0.05 zeros out opacities in
    # ~50 steps and the AA rasterizer trips on degenerate splats (observed:
    # jobs 173240/241/242 illegal-memory at iter ~3500 even with xyz lr at 8e-6).
    bags_opt.feature_lr  = bags_opt.feature_lr  * args.lr_scale
    bags_opt.opacity_lr  = bags_opt.opacity_lr  * args.lr_scale
    bags_opt.scaling_lr  = bags_opt.scaling_lr  * args.lr_scale
    bags_opt.rotation_lr = bags_opt.rotation_lr * args.lr_scale
    bags_opt.ms_steps = max(6000, args.iters)
    # mask comes from blur-kernel branch; if branch is off, mask loss is N/A
    bags_opt.use_mask_loss = bool(args.use_blur_kernel)
    bags_opt.use_depth_loss = False
    bags_opt.use_rgbtv_loss = False
    bags_opt.white_background = False
    print(f"[bags_offline] densify={'OFF' if args.no_densify else 'ON'}  "
          f"lr_scale={args.lr_scale}  "
          f"lrs: xyz={bags_opt.position_lr_init:.2e} feat={bags_opt.feature_lr:.2e} "
          f"opa={bags_opt.opacity_lr:.2e} scl={bags_opt.scaling_lr:.2e} "
          f"rot={bags_opt.rotation_lr:.2e}")

    # ----- build BAGS Camera lists at multiple resolutions (canonical scale=4/2/1) -----
    bags_cams_full = build_bags_cameras(ckpt["cameras"], image_scale=1.0)
    H = bags_cams_full[0].image_height
    W = bags_cams_full[0].image_width
    bags_cams = bags_cams_full  # default reference (single-res, used for filter_3D etc.)
    if args.use_blur_kernel:
        cams_by_scale = {
            4.0: build_bags_cameras(ckpt["cameras"], image_scale=4.0),
            2.0: build_bags_cameras(ckpt["cameras"], image_scale=2.0),
            1.0: bags_cams_full,
        }
        print(f"[bags_offline] multi-res cams built: "
              f"scale4={tuple(cams_by_scale[4.0][0].original_image.shape)}, "
              f"scale2={tuple(cams_by_scale[2.0][0].original_image.shape)}, "
              f"scale1={tuple(cams_by_scale[1.0][0].original_image.shape)}")
    else:
        cams_by_scale = {1.0: bags_cams_full}

    # ----- restore canonical BAGS GaussianModel from our ckpt -----
    # When BPN is in use, sniff the actual sizing (inp_shape[0]=400 max-cam
    # embedding, ks_ss=3, ks1=3, ks2=5, ks3=9 for our online phase) so the
    # saved state_dicts load cleanly. Slots 36..399 are uninitialized but
    # never indexed because cam uids only go 0..35.
    if args.use_blur_kernel:
        inp_shape, ks1, ks2, ks3, ks_ss = sniff_bpn_sizing(gck, H, W)
        print(f"[bags_offline] BPN sizing sniffed: inp_shape={inp_shape} "
              f"ks=(ms:{ks1},{ks2},{ks3}; ss:{ks_ss})")
    else:
        inp_shape = [len(bags_cams), H, W]
        ks1, ks2, ks3, ks_ss = (bags_opt.kernel_size1, bags_opt.kernel_size2,
                                bags_opt.kernel_size3, bags_opt.kernel_size_ss)
        print(f"[bags_offline] bags inp_shape={inp_shape}")

    bags_gaussians = restore_bags_gaussians(
        gck, bags_opt, inp_shape,
        ks1=ks1, ks2=ks2, ks3=ks3, ks_ss=ks_ss,
        not_use_rgbd=bags_opt.not_use_rgbd, not_use_pe=bags_opt.not_use_pe,
        restore_bpn=args.use_blur_kernel,
    )
    cameras_extent = float(gck["spatial_lr_scale"])
    print(f"[bags_offline] gaussians={bags_gaussians._xyz.shape[0]}  "
          f"spatial_lr_scale={cameras_extent:.4f}")

    scene = StubScene(bags_gaussians, cams_by_scale, cameras_extent,
                      model_path=save_dir, orig_h=H, orig_w=W)

    # ----- recompute filter_3D over our kf cameras (canonical iter-0 call) -----
    bags_gaussians.compute_3D_filter(cameras=scene.getTrainCameras())

    # ----- (optional) make per-cam exposure trainable -----
    if args.train_exposure:
        from torch import nn as _nn
        n_added = 0
        for cam in bags_cams:
            if cam.exposure_a is None:
                continue
            cam.exposure_a = _nn.Parameter(cam.exposure_a.detach().clone().requires_grad_(True))
            cam.exposure_b = _nn.Parameter(cam.exposure_b.detach().clone().requires_grad_(True))
            bags_gaussians.optimizer.add_param_group({
                "params": [cam.exposure_a], "lr": 0.001,
                "name": f"exposure_a_{cam.uid}",
            })
            bags_gaussians.optimizer.add_param_group({
                "params": [cam.exposure_b], "lr": 0.001,
                "name": f"exposure_b_{cam.uid}",
            })
            n_added += 1
        print(f"[bags_offline] train_exposure ON: added {n_added*2} per-cam exposure "
              f"param groups (lr=0.001 each, matches src/mapper.py:1557)")

    # ----- canonical BAGS pipe params -----
    class _Pipe:
        debug = False
        convert_SHs_python = False
        compute_cov3D_python = False
    pipe = _Pipe()
    background = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    eval_iters_set = {int(s) for s in args.eval_iters.split(",") if s.strip()}

    # Pre-compute the trajectory alignment used by eval_rendering. Done once
    # because cams.R / cams.T don't change during BAGS training (no pose grads).
    r_a = traj_align.get("r_a")
    t_a = traj_align.get("t_a")
    global_scale = traj_align.get("global_scale", 1.0)
    cams = our_mapper.cameras
    traj_est_local = [
        np.linalg.inv(gen_pose_matrix(cams[kf].R, cams[kf].T))
        for kf in our_mapper.video_idxs
    ]
    if cfg["dataset"] != "exblurf_motion":
        if r_a is None or t_a is None:
            raise RuntimeError("ckpt missing traj alignment (r_a/t_a)")
        traj_est_aligned_path = PosePath3D(poses_se3=traj_est_local)
        traj_est_aligned_path.scale(global_scale)
        traj_est_aligned_path.transform(lie.se3(r_a, t_a))
        traj_for_eval = list(traj_est_aligned_path.poses_se3)
    else:
        global_scale = 1.0
        traj_for_eval = None

    def do_eval(iteration_tag):
        """Snapshot bags_gaussians into mapper, run eval_rendering, log PSNR."""
        g = our_mapper.gaussians
        # DEBUG: skip the copy entirely. If PSNR != ~25, the bug is upstream
        # of do_eval (driver init or training corrupts mapper state). If PSNR
        # == ~25, the param-replacement copy is the bug.
        if os.environ.get("BAGS_SKIP_GAUSSIAN_COPY", "0") == "1":
            print(f"[bags_offline] DEBUG: skipping bags->mapper copy for {iteration_tag}")
        else:
            with torch.no_grad():
                from torch import nn as _nn
                # If gaussian counts match (no densify or densify since last eval
                # didn't change count): use .data.copy_() to preserve Parameter
                # object identity (verified necessary for correct eval — see SH
                # bug investigation 2026-05-25). If counts differ (densify added
                # gaussians): must replace the Parameter, no choice. With SH fix
                # in place this is safe for eval.
                same = (g._xyz.shape[0] == bags_gaussians._xyz.shape[0])
                if same:
                    g._xyz.data.copy_(bags_gaussians._xyz.detach())
                    g._features_dc.data.copy_(bags_gaussians._features_dc.detach())
                    g._features_rest.data.copy_(bags_gaussians._features_rest.detach())
                    g._scaling.data.copy_(bags_gaussians._scaling.detach())
                    g._rotation.data.copy_(bags_gaussians._rotation.detach())
                    g._opacity.data.copy_(bags_gaussians._opacity.detach())
                    g.max_radii2D.copy_(bags_gaussians.max_radii2D.detach())
                else:
                    g._xyz          = _nn.Parameter(bags_gaussians._xyz.detach().clone())
                    g._features_dc  = _nn.Parameter(bags_gaussians._features_dc.detach().clone())
                    g._features_rest = _nn.Parameter(bags_gaussians._features_rest.detach().clone())
                    g._scaling      = _nn.Parameter(bags_gaussians._scaling.detach().clone())
                    g._rotation     = _nn.Parameter(bags_gaussians._rotation.detach().clone())
                    g._opacity      = _nn.Parameter(bags_gaussians._opacity.detach().clone())
                    g.max_radii2D   = bags_gaussians.max_radii2D.detach().clone()
                    # When sizes differ, mapper's filter_3D is also stale (its
                    # shape was N_old, not N_new). Recompute on the current
                    # cameras so the renderer's AA path doesn't index off the
                    # end of a stale filter_3D buffer.
                    if hasattr(bags_gaussians, "filter_3D"):
                        g.filter_3D = bags_gaussians.filter_3D.detach().clone()
                # Do NOT copy active_sh_degree — keep mapper's original value
                # (0 in our ckpt). _features_rest is (N, 0, 3) so any value > 0
                # makes the rasterizer read garbage.
                g.spatial_lr_scale = bags_gaussians.spatial_lr_scale

        t_e = time.time()
        eval_rendering(
            our_mapper, save_dir,
            iteration=iteration_tag, monocular=True,
            mesh=cfg["meshing"]["mesh"],
            traj_est_aligned=traj_for_eval,
            global_scale=global_scale,
            scene=cfg["scene"],
            eval_mesh=False,
            gt_mesh_path=cfg["meshing"]["gt_mesh_path"],
        )
        res_path = f"{save_dir}/psnr/{iteration_tag}/final_result.json"
        if os.path.exists(res_path):
            r = json.load(open(res_path))
            print(f"[bags_offline] EVAL {iteration_tag}: mean_psnr = "
                  f"{r.get('mean_psnr', -1):.3f}  (eval took {(time.time()-t_e)/60:.1f}min)")
        else:
            print(f"[bags_offline] WARNING: {res_path} not produced")
        torch.cuda.empty_cache()

    # ----- BPN composite plumbing (canonical multi-scale schedule) -----
    unfold1 = unfold2 = unfold3 = unfold_ss = None
    if args.use_blur_kernel:
        unfold1   = torch.nn.Unfold(kernel_size=(ks1, ks1),     padding=ks1//2).cuda()
        unfold2   = torch.nn.Unfold(kernel_size=(ks2, ks2),     padding=ks2//2).cuda()
        unfold3   = torch.nn.Unfold(kernel_size=(ks3, ks3),     padding=ks3//2).cuda()
        unfold_ss = torch.nn.Unfold(kernel_size=(ks_ss, ks_ss), padding=ks_ss//2).cuda()
        # canonical BAGS train.py:132 — use_another_mlp=True iff ks_ss != ks3
        bags_opt.use_another_mlp = (ks_ss != ks3)
        print(f"[bags_offline] blur-kernel composite ENABLED (canonical multi-scale): "
              f"ks=(ms:{ks1},{ks2},{ks3}; ss:{ks_ss}) use_another_mlp={bags_opt.use_another_mlp}")
    upsample_iter = [3000, 6000]  # canonical scale/kernel switch points

    # ----- canonical training loop (multi-res ramp when --use_blur_kernel) -----
    viewpoint_stack = []
    ema_loss = 0.0
    t_train_start = time.time()
    cur_scale = 4.0 if args.use_blur_kernel else 1.0
    print(f"[bags_offline] iter 1: starting at scale={cur_scale}")
    for iteration in range(1, bags_opt.iterations + 1):
        # canonical BAGS upsample at iter 3000 / 6000
        if args.use_blur_kernel and iteration in upsample_iter:
            cur_scale = 2.0 if iteration == 3000 else 1.0
            viewpoint_stack = scene.getTrainCameras(scale=cur_scale).copy()
            print(f"[bags_offline] iter {iteration}: CHANGE RESOLUTION to scale={cur_scale}")
        cur_lr = bags_gaussians.update_learning_rate(iteration)

        # DO NOT call oneupSHdegree(). Our ckpt has _features_rest shape
        # (N, 0, 3) — the online phase never expanded beyond SH degree 0.
        # Calling oneupSHdegree advances active_sh_degree but does NOT allocate
        # the missing rest channels; the rasterizer then reads uninitialized
        # memory and produces yellow garbage (verified failure: all lr-scale
        # values > 0 collapsed to ~8.4 PSNR independent of lr because the SH
        # bug dominates by iter 5000).

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras(scale=cur_scale).copy()
        cam_idx = randint(0, len(viewpoint_stack) - 1)
        viewpoint_cam = viewpoint_stack.pop(cam_idx)

        render_pkg = gs_render(
            viewpoint_cam, bags_gaussians, pipe, background,
        )
        image = render_pkg["render"]
        depth = render_pkg["depth"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        # Apply per-camera exposure compensation BEFORE loss, mirroring
        # src/mapper.py:1307 + eval_utils.py:452 (both detach the params).
        # Without this, gaussians learn to render in POST-exposure space and
        # eval's exp(a)*render+b double-counts — verified failure: yellow-
        # saturated render with PSNR 8.96 while depth L1 stays at 0.07 (depth
        # path doesn't go through exposure).
        if hasattr(viewpoint_cam, "exposure_a") and viewpoint_cam.exposure_a is not None:
            if args.train_exposure:
                # Let gradient flow into per-cam exposure params (registered in optimizer)
                image = torch.exp(viewpoint_cam.exposure_a) * image \
                      + viewpoint_cam.exposure_b
            else:
                image = torch.exp(viewpoint_cam.exposure_a.detach()) * image \
                      + viewpoint_cam.exposure_b.detach()

        gt_image = viewpoint_cam.original_image.cuda()

        # Optional BAGS blur-kernel composite branch (single-scale ss).
        # blur_image = mask*kernel(image) + (1-mask)*image, supervised vs gt.
        # Uses viewpoint_cam.uid (stable 0..N-1) as BPN index, not the stack
        # position (which drifts because we pop). When GT is EVSSM-deblurred
        # the kernel will tend toward identity; when GT is blurry it learns
        # the per-cam PSF (canonical BAGS use case).
        mask_loss_term = torch.tensor(0.0, device="cuda")
        if args.use_blur_kernel and unfold_ss is not None:
            # canonical BAGS train.py:231-270 — multi-scale kernel schedule
            shuffle_rgb   = image.unsqueeze(0)
            shuffle_depth = depth.unsqueeze(0) - depth.min()
            shuffle_depth = shuffle_depth / (shuffle_depth.max() + 1e-8)
            pos_enc = get_2d_emb(1, shuffle_rgb.shape[-2], shuffle_rgb.shape[-1],
                                 16, torch.device("cuda"))
            bpn_idx = int(viewpoint_cam.uid)
            rgbd_in = torch.cat([shuffle_rgb, shuffle_depth], 1).detach()

            # NOTE: mlp_rgb_ms.forward's 4th arg is a STAGE INDICATOR (1, 2, 3),
            # NOT the iteration counter. Canonical BAGS train.py passes ori_iter
            # which always hits the `else: return head3` branch — a bug there.
            # Here we pass the actual stage so head1/2/3 returns weights matching
            # the unfold's ks. ss has only head1, ignores the stage arg.
            if iteration < 3000:
                kernel_weights, mask = bags_gaussians.mlp_rgb_ms(bpn_idx, pos_enc, rgbd_in, 1)
                _ks = ks1;  _uf = unfold1
            elif iteration < 6000:
                kernel_weights, mask = bags_gaussians.mlp_rgb_ms(bpn_idx, pos_enc, rgbd_in, 2)
                _ks = ks2;  _uf = unfold2
            else:
                if iteration > bags_opt.ms_steps and bags_opt.use_another_mlp:
                    kernel_weights, mask = bags_gaussians.mlp_rgb_ss(bpn_idx, pos_enc, rgbd_in, iteration)
                    _ks = ks_ss;  _uf = unfold_ss
                else:
                    kernel_weights, mask = bags_gaussians.mlp_rgb_ms(bpn_idx, pos_enc, rgbd_in, 3)
                    _ks = ks3;  _uf = unfold3

            patches = _uf(shuffle_rgb)
            patches = patches.view(1, 3, _ks ** 2,
                                   shuffle_rgb.shape[-2], shuffle_rgb.shape[-1])
            kernel_weights = kernel_weights.unsqueeze(1)
            rgb  = torch.sum(patches * kernel_weights, 2)[0]
            mask = mask[0]
            blur_image = mask * rgb + (1 - mask) * image
            loss_target = blur_image
            mask_loss_term = bags_opt.mask_loss_alpha * mask.mean()
        else:
            loss_target = image

        Ll1 = l1_loss(loss_target, gt_image)
        loss = (1.0 - bags_opt.lambda_dssim) * Ll1 \
            + bags_opt.lambda_dssim * (1.0 - ssim(loss_target, gt_image)) \
            + mask_loss_term

        # Sharp-frame loss up-weighting (mirrors src/mapper.py:1697-1698):
        # `loss_weight = 1.0 if cam.is_blurry else sharp_weight_value`
        # Makes BAGS apples-to-apples with our refine on the sharp-only metric.
        if args.sharp_weight != 1.0 and not getattr(viewpoint_cam, "is_blurry", True):
            loss = loss * args.sharp_weight

        if args.lambda_depth > 0.0 and viewpoint_cam.gt_depth is not None:
            gt_depth = viewpoint_cam.gt_depth.cuda()
            # depth from rasterizer is (H,W) or (1,H,W); align shape
            rd = depth.squeeze(0) if depth.dim() == 3 else depth
            mask = gt_depth > 0
            if mask.any():
                Ldepth = (rd[mask] - gt_depth[mask]).abs().mean()
                loss = loss + args.lambda_depth * Ldepth

        loss.backward()
        ema_loss = 0.4 * loss.item() + 0.6 * ema_loss

        with torch.no_grad():
            if iteration < bags_opt.densify_until_iter:
                bags_gaussians.max_radii2D[visibility_filter] = torch.max(
                    bags_gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter])
                bags_gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > bags_opt.densify_from_iter and \
                        iteration % bags_opt.densification_interval == 0:
                    size_threshold = 20 if iteration > bags_opt.opacity_reset_interval else None
                    dgt = bags_opt.densify_grad_threshold if bags_opt.init_dgt < 0 else bags_opt.init_dgt
                    min_opacity = bags_opt.min_opacity if bags_opt.init_opacity < 0 else bags_opt.init_opacity
                    bags_gaussians.densify_and_prune(
                        dgt, min_opacity, scene.cameras_extent, size_threshold)
                    bags_gaussians.compute_3D_filter(cameras=scene.getTrainCameras())

                if iteration % bags_opt.opacity_reset_interval == 0:
                    bags_gaussians.reset_opacity()

            # Periodic filter_3D refresh in the tail. Canonical BAGS does this
            # every 100 iters when densify is off; we do every 1000 to keep
            # the log readable. Stale filter_3D over many gentle-lr steps can
            # produce degenerate AA scales that crash the rasterizer.
            if iteration % 1000 == 0 and iteration > bags_opt.densify_until_iter \
                    and iteration < bags_opt.iterations - 100:
                bags_gaussians.compute_3D_filter(cameras=scene.getTrainCameras())

            if iteration < bags_opt.iterations:
                bags_gaussians.optimizer.step()
                bags_gaussians.optimizer.zero_grad(set_to_none=True)

        if iteration % 500 == 0:
            elapsed = time.time() - t_train_start
            print(f"[bags_offline] iter={iteration:6d}/{bags_opt.iterations}  "
                  f"loss={ema_loss:.5f}  N_g={bags_gaussians._xyz.shape[0]}  "
                  f"lr={cur_lr:.2e}  elapsed={elapsed/60:.1f}min")

        if iteration in eval_iters_set:
            do_eval(f"after_refine_{iteration}")

    print(f"[bags_offline] train done in {(time.time()-t_train_start)/60:.1f} min")

    # ----- final eval -----
    do_eval("after_refine")


if __name__ == "__main__":
    main()
    # Same os._exit hack as replay_refine.py — slam ctor spawns mp workers that
    # won't terminate cleanly when we bypass slam.run().
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

"""Diagnostic: load ckpt, render with BAGS Camera + our gs_render directly,
compute PSNR vs each KF's stored EVSSM-deblurred image. If this matches
before_refine PSNR (~25), my training is destroying state. If it's ~9,
my Camera/render plumbing is the bug.
"""
import os, sys, time, math
import numpy as np
import torch

_REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "thirdparty", "BAGS"))

from thirdparty.glorie_slam import config
from thirdparty.BAGS.arguments import ModelParams, OptimizationParams, PipelineParams
from thirdparty.gaussian_splatting.gaussian_renderer import render as gs_render
from src.slam import SLAM
from src.mapper import Mapper
from src.utils.datasets import get_dataset
from src.utils.refine_checkpoint import load_checkpoint
from src.utils.common import setup_seed
from bags_native_offline.adapter import restore_bags_gaussians, build_bags_cameras


def psnr_t(a, b):
    mse = ((a - b) ** 2).mean().item()
    return -10 * math.log10(max(mse, 1e-12))


def main(cfg_path, ckpt_path):
    cfg = config.load_config(cfg_path, "./configs/unblur_slam.yaml")
    setup_seed(cfg["setup_seed"])
    dataset = get_dataset(cfg)
    slam = SLAM(cfg, dataset)
    slam.start_time_total = time.time()
    slam.start_time_online = time.time()
    mapper = Mapper(slam, pipe=None)
    slam.mapper = mapper
    load_checkpoint(mapper, ckpt_path)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    gck = ckpt["gaussians"]

    from argparse import ArgumentParser
    p = ArgumentParser(); lp, op, pp = ModelParams(p), OptimizationParams(p), PipelineParams(p)
    opt = p.parse_args([])
    bags_cams = build_bags_cameras(ckpt["cameras"])
    H, W = bags_cams[0].image_height, bags_cams[0].image_width
    bags_gaussians = restore_bags_gaussians(
        gck, opt, [len(bags_cams), H, W],
        ks1=opt.kernel_size1, ks2=opt.kernel_size2,
        ks3=opt.kernel_size3, ks_ss=opt.kernel_size_ss,
    )
    bags_gaussians.compute_3D_filter(cameras=bags_cams)

    class _Pipe:
        debug = False; convert_SHs_python = False; compute_cov3D_python = False
    pipe = _Pipe()
    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    # Test 1: render via BAGS Camera (what my training loop uses)
    psnrs_bagscam = []
    for cam in bags_cams:
        render_pkg = gs_render(cam, bags_gaussians, pipe, bg)
        img = render_pkg["render"].clamp(0, 1)
        gt = cam.original_image.cuda()
        psnrs_bagscam.append(psnr_t(img, gt))
    print(f"[diag] BAGS-Camera + gs_render → mean PSNR = "
          f"{sum(psnrs_bagscam)/len(psnrs_bagscam):.3f}  "
          f"({min(psnrs_bagscam):.2f}..{max(psnrs_bagscam):.2f})")

    # Test 2: render via OUR mapper.cameras (what eval_rendering uses)
    psnrs_ourcam = []
    cams_sorted = sorted(mapper.cameras.items(), key=lambda kv: kv[0])
    for kf, cam in cams_sorted:
        render_pkg = gs_render(cam, mapper.gaussians, pipe, bg)
        img = render_pkg["render"].clamp(0, 1)
        gt = cam.original_image.cuda()
        psnrs_ourcam.append(psnr_t(img, gt))
    print(f"[diag] OUR-Camera  + gs_render → mean PSNR = "
          f"{sum(psnrs_ourcam)/len(psnrs_ourcam):.3f}  "
          f"({min(psnrs_ourcam):.2f}..{max(psnrs_ourcam):.2f})")

    # Cross-check: diff the matrices for KF 0
    kf0 = sorted(mapper.cameras.keys())[0]
    ourc = mapper.cameras[kf0]
    bagsc = bags_cams[0]
    print(f"[diag] KF {kf0}: world_view_transform diff = "
          f"{(ourc.world_view_transform - bagsc.world_view_transform).abs().max().item():.6f}  "
          f"projection_matrix diff = "
          f"{(ourc.projection_matrix - bagsc.projection_matrix).abs().max().item():.6f}  "
          f"FoVx diff = {abs(ourc.FoVx - bagsc.FoVx):.6f}  "
          f"FoVy diff = {abs(ourc.FoVy - bagsc.FoVy):.6f}")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main("configs/deblur_nerf_motion/blurbasket_bags_native_lr1e3.yaml",
         "output_ckpt_smoke_AB/blurbasket_before_refine.pt")

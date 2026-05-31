"""Translate our before_refine.pt ckpt -> canonical BAGS GaussianModel + Cameras."""
import numpy as np
import torch
from torch import nn

from thirdparty.BAGS.scene.cameras import Camera as BAGSCamera
from thirdparty.BAGS.scene.gaussian_model import GaussianModel as BAGSGaussianModel


def sniff_bpn_sizing(gck, fallback_h, fallback_w):
    """Read inp_shape[0] (max-camera embedding size) + ks_ss / ks1 / ks2 / ks3
    out of the saved BPN state_dicts so the freshly-built canonical BAGS
    GaussianModel can host the saved weights without shape mismatch.
    """
    import math
    ss = gck.get("mlp_rgb_ss") or {}
    ms = gck.get("mlp_rgb_ms") or {}

    def _ks(sd, head_key):
        if head_key not in sd:
            return None
        return int(round(sd[head_key].shape[0] ** 0.5))

    inp0 = ss.get("embedding_camera.weight")
    if inp0 is None:
        inp0 = ms.get("embedding_camera.weight")
    n_cam_emb = int(inp0.shape[0]) if inp0 is not None else 400
    ks_ss = _ks(ss, "mlp_head1.weight") or 17
    ks1   = _ks(ms, "mlp_head1.weight") or 5
    ks2   = _ks(ms, "mlp_head2.weight") or 9
    ks3   = _ks(ms, "mlp_head3.weight") or 17
    return [n_cam_emb, fallback_h, fallback_w], ks1, ks2, ks3, ks_ss


def restore_bags_gaussians(gck, opt, inp_shape, ks1, ks2, ks3, ks_ss,
                           not_use_rgbd=False, not_use_pe=False,
                           restore_bpn=False):
    """Build a canonical BAGS GaussianModel from our ckpt's gaussians dict.

    Mirrors BAGSGaussianModel.restore() but skips Adam state restore so the
    optimizer starts fresh (cleaner separation between our online phase and
    BAGS's offline schedule — momentum buffers from a different lr regime
    would just bias the test).

    restore_bpn=True loads the online-phase BPN state_dicts so the blur-
    kernel composite branch in the training loop is supervised against an
    initialized network rather than fresh random.
    """
    g = BAGSGaussianModel(
        sh_degree=opt.sh_degree if hasattr(opt, "sh_degree") else 3,
        inp_shape=inp_shape,
        ks1=ks1, ks2=ks2, ks3=ks3, ks_ss=ks_ss,
        not_use_rgbd=not_use_rgbd, not_use_pe=not_use_pe,
    )

    g.active_sh_degree = int(gck["active_sh_degree"])
    g._xyz          = nn.Parameter(gck["_xyz"].to("cuda").requires_grad_(True))
    g._features_dc  = nn.Parameter(gck["_features_dc"].to("cuda").requires_grad_(True))
    g._features_rest = nn.Parameter(gck["_features_rest"].to("cuda").requires_grad_(True))
    g._scaling      = nn.Parameter(gck["_scaling"].to("cuda").requires_grad_(True))
    g._rotation     = nn.Parameter(gck["_rotation"].to("cuda").requires_grad_(True))
    g._opacity      = nn.Parameter(gck["_opacity"].to("cuda").requires_grad_(True))
    g.max_radii2D   = gck["max_radii2D"].to("cuda")
    g.spatial_lr_scale = float(gck["spatial_lr_scale"])

    g.training_setup(opt)
    g.xyz_gradient_accum = gck["xyz_gradient_accum"].to("cuda")
    if gck.get("denom") is not None:
        g.denom = gck["denom"].to("cuda")

    if restore_bpn:
        if gck.get("mlp_rgb_ss") is not None:
            g.mlp_rgb_ss.load_state_dict(gck["mlp_rgb_ss"])
        if gck.get("mlp_rgb_ms") is not None:
            g.mlp_rgb_ms.load_state_dict(gck["mlp_rgb_ms"])
    return g


def _downsample_image_tensor(img, scale):
    """Bilinear downscale (3,H,W) by integer factor; returns (3, H/scale, W/scale)."""
    if scale == 1.0:
        return img
    import torch.nn.functional as F
    if img.dim() == 3:
        img = img.unsqueeze(0)
    s = float(scale)
    h, w = img.shape[-2], img.shape[-1]
    new_h = int(round(h / s))
    new_w = int(round(w / s))
    out = F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=False)
    return out.squeeze(0)


def build_bags_cameras(cam_dicts, sort_by_uid=True, image_scale=1.0):
    """Build canonical BAGS Camera objects from our per-kf camera dicts.

    Order is significant: the BAGS BlurKernel modules index per-camera weights
    by position in this list. We sort by kf uid so the order is reproducible
    across runs.

    image_scale: downsample factor for the camera's image + image_height/width
    (mirrors canonical BAGS Scene's resolution_scales). FoV/intrinsics/world
    matrices are resolution-independent and pass through unchanged.
    """
    items = sorted(cam_dicts.items(), key=lambda kv: kv[0]) if sort_by_uid else list(cam_dicts.items())

    cams = []
    for ordinal, (kf, cd) in enumerate(items):
        R = cd["R"]
        T = cd["T"]
        if torch.is_tensor(R):
            R = R.detach().cpu().numpy()
        if torch.is_tensor(T):
            T = T.detach().cpu().numpy()
        # Convention mismatch: monogs/gaussian_splatting's getWorld2View2 uses
        # `Rt[:3,:3] = R` directly (its `.transpose()` line is commented out),
        # so monogs.Camera.R is already W2C. BAGS's getWorld2View2 (its own copy)
        # uses `Rt[:3,:3] = R.transpose()`, expecting C2W. Pre-transpose so
        # BAGS's internal transpose recovers the same W2C matrix monogs uses.
        # Verified 2026-05-25: without this, wvt diff = 0.223 → PSNR 11 vs 26.
        R_for_bags = R.T
        img = cd["original_image"]
        if img.ndim == 4:
            img = img.squeeze(0)
        if image_scale != 1.0:
            img = _downsample_image_tensor(img.float(), image_scale)
        cam = BAGSCamera(
            colmap_id=int(cd.get("uid", kf)),
            R=R_for_bags, T=T,
            FoVx=float(cd["FoVx"]), FoVy=float(cd["FoVy"]),
            image=img.float().cpu(),
            gt_alpha_mask=None,
            image_name=f"kf{int(cd.get('uid', kf)):04d}",
            uid=ordinal,
        )
        # Our gaussian_renderer reads these monogs-style pose-delta fields
        # (passed through as theta/rho into the rasterizer for pose-grad).
        # Canonical BAGS has no pose grads — keep them zero, no grad.
        cam.cam_rot_delta = torch.zeros(3, device="cuda")
        cam.cam_trans_delta = torch.zeros(3, device="cuda")
        # SLAM-estimated depth (Camera.depth in our pipeline = up-projected
        # tracker depth, what our refine uses for the mono-depth aux term).
        # Kept on CPU until needed in the loss step.
        d = cd.get("depth")
        cam.gt_depth = d.float() if d is not None and torch.is_tensor(d) else None
        # Per-camera exposure compensation params from our online phase. The
        # training loop in run_bags_native_offline.py applies these (detached)
        # BEFORE computing loss, mirroring src/mapper.py:1307 — otherwise eval
        # would double-count exposure.
        ea = cd.get("exposure_a")
        eb = cd.get("exposure_b")
        cam.exposure_a = ea.to("cuda") if ea is not None and torch.is_tensor(ea) else None
        cam.exposure_b = eb.to("cuda") if eb is not None and torch.is_tensor(eb) else None
        # Per-camera blur flag from online phase. Our refine uses
        # `loss_weight = 1.0 if cam.is_blurry else sharp_weight_value (2.0)`
        # to up-weight sharp-eval frames during refinement; the driver mirrors
        # this when --sharp_weight > 1.0 is passed.
        cam.is_blurry = bool(cd.get("is_blurry", True))
        cams.append(cam)
    return cams


def compute_extent(cam_dicts):
    """Approximate scene extent from camera centers (used as spatial_lr_scale
    fallback). We prefer the value already saved in the ckpt — this is just
    a sanity check / debug aid."""
    centers = []
    for cd in cam_dicts.values():
        R = cd["R"];  T = cd["T"]
        if torch.is_tensor(R): R = R.detach().cpu().numpy()
        if torch.is_tensor(T): T = T.detach().cpu().numpy()
        c = -R.T @ T
        centers.append(c)
    centers = np.array(centers)
    centroid = centers.mean(axis=0)
    return float(np.linalg.norm(centers - centroid, axis=1).max() * 1.1)

#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import math
import os

import torch
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)

from thirdparty.gaussian_splatting.scene.gaussian_model import GaussianModel
from thirdparty.gaussian_splatting.utils.sh_utils import eval_sh


def _renderer_revert():
    # Phase 8b rollback gate. UNBLUR_RENDERER_REVERT=1 reverts the libA-AA
    # Mip-Splatting integration to canonical Unblur-SLAM behaviour as a SET:
    #   antialiasing=True            -> False
    #   get_opacity_with_3D_filter   -> get_opacity
    #   get_scaling_with_3D_filter   -> get_scaling
    # (UNBLUR_AA_MIN_PX scale_floor is already off when AA_MIN_PX<=0.)
    return os.environ.get("UNBLUR_RENDERER_REVERT", "0") == "1"


def _use_mip(force_mip):
    """Phase 10b smart-Mip gating. Resolves effective Mip state per render call.
    force_mip=None  -> follow env (revert=1 => Mip off; revert=0 => Mip on).
    force_mip=True  -> Mip ON  (override env-revert; e.g. inside BAGS_MIP_RAMP
                       refine scale-3/2 window, or BAGS_MIP_LAST_K handoff tail).
    force_mip=False -> Mip OFF (override env-mip; e.g. outside any Mip-on window
                       when a Phase 10b knob is active)."""
    if force_mip is None:
        return not _renderer_revert()
    return bool(force_mip)


def _screen_space_scale_floor(scales, means3D, viewmatrix, tanfovx, tanfovy,
                              image_height, image_width):
    """Mip-Splatting-style screen-space low-pass surrogate (gray-speck fix,
    2026-05-19).

    The installed w-pose rasterizer (Jul-2024 build) has no antialiasing or
    3D smoothing kernel, so sub-pixel Gaussians (~half this model has
    max world-scale < 3e-3, down to 1e-7) alias to hard single-pixel splats
    of their unconverged ~gray colour -- the "gray specks" at high-contrast
    edges. We cannot fix this in the CUDA kernel without rebuilding the
    rasterizer (a known landmine), so we floor each Gaussian's world scale
    so its projected footprint is >= AA_MIN_PX pixels at its own view depth.

    Env-gated and OFF by default (UNBLUR_AA_MIN_PX unset/"0") so paper-faithful
    runs are byte-identical -- matching the codebase's UNBLUR_DETECT_ANOMALY
    convention. Set e.g. UNBLUR_AA_MIN_PX=0.5 to suppress specks at render.
    Render-only: never call this on the training/optimisation path.
    """
    try:
        blur_px = float(os.environ.get("UNBLUR_AA_MIN_PX", "0"))
    except ValueError:
        blur_px = 0.0
    if blur_px <= 0.0 or scales is None:
        return scales
    # view-space depth: p_world(1x4) @ world_view_transform -> view coords
    ones = torch.ones_like(means3D[:, :1])
    p_view = torch.cat([means3D, ones], dim=1) @ viewmatrix
    z = p_view[:, 2]
    # focal length in px; use the smaller focal (more conservative floor)
    fx = image_width / (2.0 * tanfovx)
    fy = image_height / (2.0 * tanfovy)
    focal = min(fx, fy)
    # world size that projects to blur_px pixels at depth z
    s_min = (blur_px * z.clamp(min=1e-6) / focal).unsqueeze(1)
    in_front = (z > 0).unsqueeze(1)
    return torch.where(in_front, torch.maximum(scales, s_min), scales)


def render(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    scaling_modifier=1.0,
    override_color=None,
    mask=None,
    force_mip=None,
    render_scale=1,
):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!

    render_scale (BAGS_DIRECT_MULTIRES, default 1 = no-op): rasterize at a
    genuinely lower sampling rate -- fewer pixels (image_height/width // scale)
    with FoV (tanfovx/tanfovy) unchanged, so focal-in-px shrinks. This is the
    regime original BAGS trains in (downsampled cameras + per-scale 3D filter),
    where the Mip 3D filter / dr_aa antialiasing actually band-limit a real
    low-res render -- as opposed to the SLAM default of full-res render + image
    downsample, under which Mip only over-smooths the sharp latent.
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    if pc.get_xyz.shape[0] == 0:
        return None

    screenspace_points = (
        torch.zeros_like(
            pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda"
        )
        + 0
    )
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # Direct multi-res: fewer pixels, FoV (tanfov) unchanged. No-op at scale 1.
    # Floor division to match the blur model / compute_losses `H // scale_factor`
    # convention exactly (avoids an off-by-one shape mismatch vs the GT).
    _rh = max(1, int(viewpoint_camera.image_height) // int(render_scale))
    _rw = max(1, int(viewpoint_camera.image_width) // int(render_scale))

    _mip = _use_mip(force_mip)
    raster_settings = GaussianRasterizationSettings(
        image_height=_rh,
        image_width=_rw,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        projmatrix_raw=viewpoint_camera.projection_matrix,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False,
        # Mip-Splatting AA: dr_aa adds opacity rescaling by h_convolution_scaling
        # (= sqrt(det_cov / det_cov_plus_h_cov)) for sub-pixel Gaussians.
        antialiasing=_mip,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    # Mip-splatting: use opacity adjusted by 3D filter (det-ratio compensation).
    opacity = pc.get_opacity_with_3D_filter if _mip else pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        # Mip-splatting: use scaling widened by 3D filter.
        scales = pc.get_scaling_with_3D_filter if _mip else pc.get_scaling
        if scales.shape[-1] == 1:
            scales = scales.repeat(1, 3)
        rotations = pc.get_rotation
        scales = _screen_space_scale_floor(
            scales, means3D, viewpoint_camera.world_view_transform,
            tanfovx, tanfovy,
            _rh, _rw,
        )

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if colors_precomp is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(
                -1, 3, (pc.max_sh_degree + 1) ** 2
            )
            dir_pp = pc.get_xyz - viewpoint_camera.camera_center.repeat(
                pc.get_features.shape[0], 1
            )
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    # task #20 RASTER-DIAG instrumentation removed (2026-05-19): the MCD full
    # cell crash was root-caused & fixed (get_scaling nan_to_num guard +
    # env-gated set_detect_anomaly; verified past kf 938). The per-render
    # torch.isfinite().all() scan is now stale overhead and, at the deblur_fail
    # end-of-sequence memory edge, was itself the 20 MiB allocation that tipped
    # the OOM. Removed as the diag's own "REMOVE once root-caused" note directed.

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    if mask is not None:
        rendered_image, radii, depth, opacity = rasterizer(
            means3D=means3D[mask],
            means2D=means2D[mask],
            shs=shs[mask],
            colors_precomp=colors_precomp[mask] if colors_precomp is not None else None,
            opacities=opacity[mask],
            scales=scales[mask],
            rotations=rotations[mask],
            cov3D_precomp=cov3D_precomp[mask] if cov3D_precomp is not None else None,
            theta=viewpoint_camera.cam_rot_delta,
            rho=viewpoint_camera.cam_trans_delta,
        )
    else:
        rendered_image, radii, depth, opacity, n_touched = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp,
            theta=viewpoint_camera.cam_rot_delta,
            rho=viewpoint_camera.cam_trans_delta,
        )

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        "depth": depth,
        "opacity": opacity,
        "n_touched": n_touched,
    }

def render_virtual(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    scaling_modifier=1.0,
    override_color=None,
    mask = None,
    R = None,
    t = None,
    theta = None,
    rho = None,
    force_mip=None,
    render_scale=1,
):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!

    render_scale: see render(). Direct multi-res low-res rasterization, no-op=1.
    """

    #R, t, theta, rho = viewpoint_camera.get_virtual_extrinsic(virtual_cam_idx)
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    if pc.get_xyz.shape[0] == 0:
        return None

    screenspace_points = (
        torch.zeros_like(
            pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda"
        )
        + 0
    )
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # Direct multi-res: fewer pixels, FoV (tanfov) unchanged. No-op at scale 1.
    # Floor division to match the blur model / compute_losses `H // scale_factor`
    # convention exactly (avoids an off-by-one shape mismatch vs the GT).
    _rh = max(1, int(viewpoint_camera.image_height) // int(render_scale))
    _rw = max(1, int(viewpoint_camera.image_width) // int(render_scale))

    _mip = _use_mip(force_mip)
    raster_settings = GaussianRasterizationSettings(
        image_height=_rh,
        image_width=_rw,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform_custom(R,t),
        projmatrix=viewpoint_camera.full_proj_transform_custom(R,t),
        projmatrix_raw=viewpoint_camera.projection_matrix,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center_custom(R,t),
        prefiltered=False,
        debug=False,
        antialiasing=_mip,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    # Mip-splatting (also applied in virtual-camera BAD path).
    opacity = pc.get_opacity_with_3D_filter if _mip else pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling_with_3D_filter if _mip else pc.get_scaling
        if scales.shape[-1] == 1:
            scales = scales.repeat(1, 3)
        rotations = pc.get_rotation
        scales = _screen_space_scale_floor(
            scales, means3D, viewpoint_camera.world_view_transform_custom(R,t),
            tanfovx, tanfovy,
            _rh, _rw,
        )

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if colors_precomp is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(
                -1, 3, (pc.max_sh_degree + 1) ** 2
            )
            dir_pp = pc.get_xyz - viewpoint_camera.camera_center_custom(R,t).repeat(
                pc.get_features.shape[0], 1
            )
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    # task #20 RASTER-DIAG instrumentation removed (2026-05-19): same as the
    # render() copy above. This one ran inside render_virtual -> 7x per
    # deblur_fail frame, the worst offender at the end-of-sequence memory edge.

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    if mask is not None:
        rendered_image, radii, depth, opacity = rasterizer(
            means3D=means3D[mask],
            means2D=means2D[mask],
            shs=shs[mask],
            colors_precomp=colors_precomp[mask] if colors_precomp is not None else None,
            opacities=opacity[mask],
            scales=scales[mask],
            rotations=rotations[mask],
            cov3D_precomp=cov3D_precomp[mask] if cov3D_precomp is not None else None,
            theta=theta,
            rho=rho,        
        )
    else:
        rendered_image, radii, depth, opacity, n_touched = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp,
            theta=theta,
            rho=rho,      
        )

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        "depth": depth,
        "opacity": opacity,
        "n_touched": n_touched,
    }

"""before_refine checkpoint / replay utility.

Serializes everything `Mapper.final_refine` + downstream `after_refine`
evaluation need so a single online run can be replayed against many refine
variants in minutes rather than re-running the ~30-min online phase each time.

Captures:
  - GaussianModel state: all six Parameters (xyz/features_dc/features_rest/
    scaling/rotation/opacity), the densification buffers (xyz_gradient_accum,
    denom, max_radii2D), mip-splatting per-Gaussian 3D filter, kf bookkeeping
    (unique_kfIDs, n_obs), SH state, lr schedule constants, BPN module state
    dicts (mlp_rgb_ss / mlp_rgb_ms) and the full Adam optimizer state (which
    holds first/second moments for the gaussian params AND the BPN params).
  - Mapper state: iteration_count, kf2mapper_idx, video_idxs, deblur_fail_kfs,
    deblur_kf2video, occ_aware_visibility, current_window, keyframe optimizer
    state, fake_sharp flag, initial_frame_uid.
  - Per-camera state: R/T pose, sub-frame knots (R_i/t_i + T_i_rot/trans_delta)
    for BAD-cam deblur_fail frames, cam_rot/trans_delta, exposure_a/b,
    projection_matrix, original_image, depth, intrinsics, flags (is_blurry/
    is_valid/deblur_fail), timestamp.
  - Trajectory alignment scalars (r_a, t_a, global_scale, ate_statistics).
"""
import os
import torch


CHECKPOINT_VERSION = 1


def _t(x):
    """Tensor -> CPU detached clone (safe to pickle, no autograd graph)."""
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().clone()
    return x


def _camera_to_dict(c):
    d = {
        "uid": c.uid,
        "device": str(c.device),
        "fx": float(c.fx), "fy": float(c.fy),
        "cx": float(c.cx), "cy": float(c.cy),
        "FoVx": float(c.FoVx), "FoVy": float(c.FoVy),
        "image_height": int(c.image_height),
        "image_width": int(c.image_width),
        "is_blurry": bool(c.is_blurry),
        "is_valid": bool(c.is_valid),
        "deblur_fail": bool(c.deblur_fail),
        "timestamp": c.timestamp,
        "R": _t(c.R), "T": _t(c.T),
        "R_gt": _t(c.R_gt), "T_gt": _t(c.T_gt),
        "cam_rot_delta": _t(c.cam_rot_delta.data),
        "cam_trans_delta": _t(c.cam_trans_delta.data),
        "exposure_a": _t(c.exposure_a.data),
        "exposure_b": _t(c.exposure_b.data),
        "projection_matrix": _t(c.projection_matrix),
        "original_image": _t(c.original_image),
        # depth is sometimes a Tensor, sometimes numpy ndarray — normalize to tensor.
        "depth": (_t(c.depth) if isinstance(c.depth, torch.Tensor)
                  else (torch.from_numpy(c.depth) if c.depth is not None else None)),
    }
    if c.deblur_fail:
        d.update({
            "n_virtual_cams": int(c.n_virtual_cams),
            "interpolation": c.interpolation,
            "num_control_knots": int(c.num_control_knots),
            "R_i": _t(c.R_i),
            "t_i": _t(c.t_i),
            "R_gt_motion": _t(c.R_gt_motion),
            "T_gt_motion": _t(c.T_gt_motion),
            "T_i_rot_delta": [_t(p.data) for p in c.T_i_rot_delta],
            "T_i_trans_delta": [_t(p.data) for p in c.T_i_trans_delta],
        })
    return d


def _restore_camera(d, projection_matrix_fresh):
    """Rebuild a Camera in-place from a saved dict.

    Imports lazily so this utility module can be imported on CPU without
    pulling the whole monogs stack until restore-time.
    """
    from thirdparty.monogs.utils.camera_utils import Camera
    import torch.nn as nn

    dev = d["device"]
    realgt = d.get("R_gt") if not d["deblur_fail"] else d.get("R_gt_motion")
    gt_T = torch.eye(4)
    gt_T[:3, :3] = d["R_gt"]
    gt_T[:3, 3] = d["T_gt"]

    # The Camera.__init__ ctor for deblur_fail=True requires realgt_pose; for
    # the False branch it just gets stored unused.
    realgt_pose = None
    if d["deblur_fail"]:
        # Reconstruct what init expected: shape (num_control_knots, 4, 4)
        K = d["num_control_knots"]
        realgt_pose = torch.eye(4).unsqueeze(0).expand(K, 4, 4).clone()

    c = Camera(
        uid=d["uid"],
        color=d["original_image"].to(dev) if d["original_image"] is not None else None,
        depth=d["depth"].to(dev) if d["depth"] is not None else None,
        gt_T=gt_T.to(dev),
        projection_matrix=projection_matrix_fresh,
        fx=d["fx"], fy=d["fy"], cx=d["cx"], cy=d["cy"],
        fovx=d["FoVx"], fovy=d["FoVy"],
        image_height=d["image_height"], image_width=d["image_width"],
        n_virtual_cams=d.get("n_virtual_cams", 9),
        interpolation=d.get("interpolation", "linear"),
        device=dev,
        realgt_pose=realgt_pose,
        deblur_fail=d["deblur_fail"],
    )
    # Overwrite the absolute pose stored at line 42-43 with the optimized pose.
    c.update_RT(d["R"].to(dev), d["T"].to(dev))
    c.cam_rot_delta.data.copy_(d["cam_rot_delta"].to(dev))
    c.cam_trans_delta.data.copy_(d["cam_trans_delta"].to(dev))
    c.exposure_a.data.copy_(d["exposure_a"].to(dev))
    c.exposure_b.data.copy_(d["exposure_b"].to(dev))
    c.is_blurry = d["is_blurry"]
    c.is_valid = d["is_valid"]
    c.timestamp = d["timestamp"]
    if d["deblur_fail"]:
        c.R_i = d["R_i"].to(dev)
        c.t_i = d["t_i"].to(dev)
        c.R_gt_motion = d["R_gt_motion"].to(dev)
        c.T_gt_motion = d["T_gt_motion"].to(dev)
        for i in range(d["num_control_knots"]):
            c.T_i_rot_delta[i].data.copy_(d["T_i_rot_delta"][i].to(dev))
            c.T_i_trans_delta[i].data.copy_(d["T_i_trans_delta"][i].to(dev))
    return c


def _video_state_to_dict(v):
    """Capture the subset of DepthVideo that final_refine's pose-update loop
    needs. The full DepthVideo carries huge per-keyframe fmaps/nets/inps
    half-tensors (~hundreds of MB), but final_refine only reaches into the
    video via `get_w2c_and_depth` -> `get_depth_and_pose` + `get_depth_scale_
    and_shift`, which touch only: poses, disps_up, valid_depth_mask, depth_
    scale, depth_shift, timestamp, counter. Capture exactly that slice.
    """
    if v is None:
        return None
    n = int(v.counter.value)
    return {
        "counter": n,
        "poses": _t(v.poses[:n]),
        "disps_up": _t(v.disps_up[:n]),
        "valid_depth_mask": _t(v.valid_depth_mask[:n]),
        "depth_scale": _t(v.depth_scale[:n]),
        "depth_shift": _t(v.depth_shift[:n]),
        "timestamp": _t(v.timestamp[:n]),
    }


def _restore_video_state(v, d):
    if v is None or d is None:
        return
    n = int(d["counter"])
    v.counter.value = n
    v.poses[:n] = d["poses"].to(v.poses.device)
    v.disps_up[:n] = d["disps_up"].to(v.disps_up.device)
    v.valid_depth_mask[:n] = d["valid_depth_mask"].to(v.valid_depth_mask.device)
    v.depth_scale[:n] = d["depth_scale"].to(v.depth_scale.device)
    v.depth_shift[:n] = d["depth_shift"].to(v.depth_shift.device)
    v.timestamp[:n] = d["timestamp"].to(v.timestamp.device)


def save_checkpoint(mapper, path, r_a=None, t_a=None,
                    global_scale=None, ate_statistics=None):
    g = mapper.gaussians
    ckpt = {
        "version": CHECKPOINT_VERSION,
        "gaussians": {
            "active_sh_degree": int(g.active_sh_degree),
            "max_sh_degree": int(g.max_sh_degree),
            "_xyz": _t(g._xyz.data),
            "_features_dc": _t(g._features_dc.data),
            "_features_rest": _t(g._features_rest.data),
            "_scaling": _t(g._scaling.data),
            "_rotation": _t(g._rotation.data),
            "_opacity": _t(g._opacity.data),
            "filter_3D": _t(g.filter_3D),
            "max_radii2D": _t(g.max_radii2D),
            "xyz_gradient_accum": _t(g.xyz_gradient_accum),
            "denom": _t(getattr(g, "denom", None)),
            "unique_kfIDs": _t(g.unique_kfIDs),
            "n_obs": _t(g.n_obs),
            "spatial_lr_scale": float(g.spatial_lr_scale),
            "percent_dense": float(getattr(g, "percent_dense", 0.0)),
            "lr_init": float(getattr(g, "lr_init", 0.0)),
            "lr_final": float(getattr(g, "lr_final", 0.0)),
            "lr_delay_mult": float(getattr(g, "lr_delay_mult", 0.0)),
            "max_steps": int(getattr(g, "max_steps", 0)),
            "isotropic": bool(getattr(g, "isotropic", False)),
            "mlp_base_lr": float(getattr(g, "mlp_base_lr", 5e-10)),
            "mlp_rgb_ss": (g.mlp_rgb_ss.state_dict()
                           if hasattr(g, "mlp_rgb_ss") else None),
            "mlp_rgb_ms": (g.mlp_rgb_ms.state_dict()
                           if hasattr(g, "mlp_rgb_ms") else None),
            "optimizer": g.optimizer.state_dict(),
        },
        "mapper": {
            "iteration_count": int(mapper.iteration_count),
            "last_sent": int(mapper.last_sent),
            "mapper_idx": int(mapper.mapper_idx),
            "initial_frame_uid": mapper.initial_frame_uid,
            "kf2mapper_idx": dict(mapper.kf2mapper_idx),
            "video_idxs": (list(mapper.video_idxs)
                           if hasattr(mapper, "video_idxs") else None),
            "keyframe_idxs": (list(mapper.keyframe_idxs)
                              if hasattr(mapper, "keyframe_idxs") else None),
            "is_kf": (dict(mapper.is_kf)
                      if hasattr(mapper, "is_kf") else {}),
            "depth_dict": ({k: _t(v) for k, v in mapper.depth_dict.items()}
                           if hasattr(mapper, "depth_dict") else {}),
            "deblur_fail_kfs": set(mapper.deblur_fail_kfs),
            "deblur_kf2video": dict(mapper.deblur_kf2video),
            "occ_aware_visibility": {k: _t(v)
                                     for k, v in mapper.occ_aware_visibility.items()},
            "current_window": list(mapper.current_window),
            "fake_sharp": bool(getattr(mapper, "fake_sharp", False)),
            "keyframe_optimizers_state": (mapper.keyframe_optimizers.state_dict()
                                          if mapper.keyframe_optimizers is not None
                                          else None),
        },
        "cameras": {kf: _camera_to_dict(c) for kf, c in mapper.cameras.items()},
        # DepthVideo slice that final_refine's pre-iter pose-update loop reads.
        # Without this, replay's final_refine reads zeroed video buffers and
        # overwrites every camera's R/T + depth_dict with garbage -> ~10 PSNR
        # drop. Restoring this lets the loop produce identical post-BA poses.
        "video": _video_state_to_dict(mapper.video),
        "traj_alignment": {
            "r_a": r_a, "t_a": t_a,
            "global_scale": global_scale,
            "ate_statistics": ate_statistics,
        },
    }
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    sz = os.path.getsize(path) / (1024 * 1024)
    print(f"[refine_ckpt] saved before_refine state -> {path} ({sz:.1f} MB, "
          f"{int(g._xyz.shape[0])} gaussians, {len(mapper.cameras)} cameras)")


def load_checkpoint(mapper, path):
    """Populate `mapper` (constructed but un-run) from a saved checkpoint.

    Returns the traj_alignment dict so the caller can rebuild aligned camera
    list for after_refine eval.
    """
    import torch.nn as nn
    from thirdparty.gaussian_splatting.utils.graphics_utils import getProjectionMatrix2

    ckpt = torch.load(path, map_location="cpu")
    assert ckpt["version"] == CHECKPOINT_VERSION, (
        f"unknown ckpt version {ckpt['version']}")

    g = mapper.gaussians
    gck = ckpt["gaussians"]

    # 1) Replace gaussian Parameters with the saved tensors (move to CUDA).
    g.active_sh_degree = gck["active_sh_degree"]
    g.max_sh_degree = gck["max_sh_degree"]
    g.spatial_lr_scale = gck["spatial_lr_scale"]
    g.percent_dense = gck["percent_dense"]
    g.lr_init = gck["lr_init"]
    g.lr_final = gck["lr_final"]
    g.lr_delay_mult = gck["lr_delay_mult"]
    g.max_steps = gck["max_steps"]
    g.isotropic = gck["isotropic"]
    g.mlp_base_lr = gck["mlp_base_lr"]

    g._xyz = nn.Parameter(gck["_xyz"].to("cuda").requires_grad_(True))
    g._features_dc = nn.Parameter(gck["_features_dc"].to("cuda").requires_grad_(True))
    g._features_rest = nn.Parameter(gck["_features_rest"].to("cuda").requires_grad_(True))
    g._scaling = nn.Parameter(gck["_scaling"].to("cuda").requires_grad_(True))
    g._rotation = nn.Parameter(gck["_rotation"].to("cuda").requires_grad_(True))
    g._opacity = nn.Parameter(gck["_opacity"].to("cuda").requires_grad_(True))
    g.filter_3D = gck["filter_3D"].to("cuda") if gck["filter_3D"] is not None else torch.empty(0, device="cuda")
    g.max_radii2D = gck["max_radii2D"].to("cuda")
    g.xyz_gradient_accum = gck["xyz_gradient_accum"].to("cuda")
    if gck["denom"] is not None:
        g.denom = gck["denom"].to("cuda")
    g.unique_kfIDs = gck["unique_kfIDs"]
    g.n_obs = gck["n_obs"]

    if gck["mlp_rgb_ss"] is not None and hasattr(g, "mlp_rgb_ss"):
        g.mlp_rgb_ss.load_state_dict(gck["mlp_rgb_ss"])
    if gck["mlp_rgb_ms"] is not None and hasattr(g, "mlp_rgb_ms"):
        g.mlp_rgb_ms.load_state_dict(gck["mlp_rgb_ms"])

    # 2) Re-run training_setup so the optimizer is constructed against the new
    #    Parameter objects (training_setup also re-allocates xyz_gradient_accum
    #    and denom — restore them after).
    saved_accum = g.xyz_gradient_accum.clone()
    saved_denom = g.denom.clone() if hasattr(g, "denom") else None
    g.training_setup(mapper.opt_params)
    g.xyz_gradient_accum = saved_accum
    if saved_denom is not None:
        g.denom = saved_denom

    g.optimizer.load_state_dict(gck["optimizer"])
    # Move optimizer state tensors to CUDA (load_state_dict keeps them on CPU
    # when the saved version was CPU). Without this, optimizer.step() throws.
    for state in g.optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to("cuda")

    # 3) Restore cameras. Need to recreate the projection matrix (it depends on
    #    intrinsics + image dims which are already in the saved dict).
    mapper.cameras = {}
    for kf, cd in ckpt["cameras"].items():
        proj = getProjectionMatrix2(
            znear=0.01, zfar=100.0,
            fx=cd["fx"], fy=cd["fy"],
            cx=cd["cx"], cy=cd["cy"],
            W=cd["image_width"], H=cd["image_height"],
        ).transpose(0, 1).to(cd["device"])
        mapper.cameras[kf] = _restore_camera(cd, proj)

    # 4) Restore mapper bookkeeping.
    m = ckpt["mapper"]
    mapper.iteration_count = m["iteration_count"]
    mapper.last_sent = m["last_sent"]
    mapper.mapper_idx = m["mapper_idx"]
    mapper.initial_frame_uid = m["initial_frame_uid"]
    mapper.kf2mapper_idx = m["kf2mapper_idx"]
    if m["video_idxs"] is not None:
        mapper.video_idxs = m["video_idxs"]

    # keyframe_idxs / is_kf / depth_dict were online-only attrs not captured in
    # v1 of the checkpoint. Reconstruct from cameras when absent (the camera
    # `timestamp` field holds what would have been appended to keyframe_idxs;
    # depth_dict[video_idx] is the same depth tensor stored on the Camera).
    if m.get("keyframe_idxs") is not None:
        mapper.keyframe_idxs = m["keyframe_idxs"]
    else:
        mapper.keyframe_idxs = [mapper.cameras[v].timestamp
                                for v in mapper.video_idxs]
    if m.get("is_kf"):
        mapper.is_kf = m["is_kf"]
    else:
        mapper.is_kf = {v: True for v in mapper.video_idxs}
    if m.get("depth_dict"):
        mapper.depth_dict = {k: (v.to("cuda") if isinstance(v, torch.Tensor) else v)
                             for k, v in m["depth_dict"].items()}
    else:
        mapper.depth_dict = {}
        for v in mapper.video_idxs:
            d = mapper.cameras[v].depth
            if isinstance(d, torch.Tensor):
                mapper.depth_dict[v] = d.to("cuda")
            elif d is not None:
                mapper.depth_dict[v] = torch.from_numpy(d).to("cuda")

    mapper.deblur_fail_kfs = m["deblur_fail_kfs"]

    # Restore the DepthVideo slice so final_refine's pose-update loop sees the
    # same poses/disps/masks/depth_scale/shift as Phase A did at refine time.
    if ckpt.get("video") is not None:
        _restore_video_state(mapper.video, ckpt["video"])
    mapper.deblur_kf2video = m["deblur_kf2video"]
    mapper.occ_aware_visibility = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v
                                   for k, v in m["occ_aware_visibility"].items()}
    mapper.current_window = m["current_window"]
    mapper.fake_sharp = m["fake_sharp"]

    # final_refine REBUILDS keyframe_optimizers internally before its iter
    # loop (see mapper.py: `self.keyframe_optimizers = torch.optim.Adam(...)`
    # around line 1611), so leaving it None here is fine.
    mapper.keyframe_optimizers = None

    # blur_model is normally instantiated in `initialize_map()` during the
    # online phase — it isn't reconstructed inside final_refine. Without it,
    # final_refine crashes on `self.blur_model(...)`. Construct it here from
    # the (already-restored) gaussians + config.
    if mapper.config.get("deblur", {}).get("open", False):
        from src.utils.motion_and_defocus_blur_mlp import CompositeBlurModel
        mapper.blur_model = CompositeBlurModel(mapper.gaussians, mapper.config)

    print(f"[refine_ckpt] loaded {path}: "
          f"{int(g._xyz.shape[0])} gaussians, {len(mapper.cameras)} cameras, "
          f"iter={mapper.iteration_count}")
    return ckpt["traj_alignment"]

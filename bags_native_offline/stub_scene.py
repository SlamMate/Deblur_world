"""Minimal Scene shim so canonical BAGS code paths get cameras_extent +
getTrainCameras() without going through COLMAP/transforms_train.json."""


class StubScene:
    def __init__(self, gaussians, train_cameras_by_scale, cameras_extent, model_path,
                 orig_h, orig_w):
        """train_cameras_by_scale: dict mapping scale (float) -> list[Camera].
        For single-scale usage, pass {1.0: cams}. For canonical multi-scale BAGS,
        pass {4.0: cams_q, 2.0: cams_h, 1.0: cams_f}.
        """
        self.gaussians = gaussians
        if isinstance(train_cameras_by_scale, dict):
            self._cams_by_scale = {float(k): list(v) for k, v in train_cameras_by_scale.items()}
        else:
            # back-compat: bare list = single-scale at 1.0
            self._cams_by_scale = {1.0: list(train_cameras_by_scale)}
        self.cameras_extent = float(cameras_extent)
        self.model_path = model_path
        self.orig_h = int(orig_h)
        self.orig_w = int(orig_w)

    def getTrainCameras(self, scale=1.0):
        s = float(scale)
        if s not in self._cams_by_scale:
            raise ValueError(f"StubScene has scales {sorted(self._cams_by_scale)}; got {scale}")
        return list(self._cams_by_scale[s])

    def getTestCameras(self, scale=1.0):
        return []

    def save(self, iteration):
        pass

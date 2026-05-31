#!/bin/bash
# Diagnostic: what does the all6000 node actually have, and does adding
# open3d's own bundled libGL stack to LD_LIBRARY_PATH fix the import?
set -o pipefail
cd /ivi/zfs/s0/original_homes/qzhang/BAGS-SLAM
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-LP64}"
export MKL_THREADING_LAYER="${MKL_THREADING_LAYER:-GNU}"
source /home/qzhang/anaconda3/etc/profile.d/conda.sh
conda activate /ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam
ENV=/ivi/zfs/s0/original_homes/qzhang/conda_env/splat-slam
O3D="$ENV/lib/python3.10/site-packages/open3d"

echo "[node $(hostname)]"
echo "=== which GL/X11 libs exist on THIS node (system) ==="
for lib in libGL.so.1 libEGL.so.1 libglapi.so.0 libdrm.so.2 libX11.so.6 \
           libXext.so.6 libX11-xcb.so.1 libxcb.so.1 libGLdispatch.so.0 \
           libGLX.so.0 libOpenGL.so.0; do
  p=$( { ldconfig -p 2>/dev/null | grep -m1 " $lib " | awk '{print $NF}'; } )
  [ -z "$p" ] && for d in /lib64 /usr/lib64 /usr/lib/x86_64-linux-gnu; do
    [ -e "$d/$lib" ] && p="$d/$lib" && break
  done
  echo "  $lib -> ${p:-MISSING on node}"
done

echo "=== attempt import with candidate LD_LIBRARY_PATH ==="
export LD_LIBRARY_PATH="$O3D:$ENV/lib:${LD_LIBRARY_PATH:-}"
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo "--- ldd of bundled libGL (unresolved = 'not found') ---"
ldd "$O3D/libGL.so.1" 2>/dev/null | grep -i 'not found' || echo "  (all libGL deps resolved)"
echo "--- python: import open3d ---"
python - <<'PY'
import sys
try:
    import open3d as o3d
    print("OPEN3D OK", o3d.__version__)
    sys.exit(0)
except Exception as e:
    import traceback; traceback.print_exc()
    print("OPEN3D FAIL:", e)
    sys.exit(1)
PY
echo "diag exit=$?"

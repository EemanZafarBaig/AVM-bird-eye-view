import numpy as np
import cv2
from .config import (
    intrinsic_fish, intrinsic_undis, UNDIS_W, UNDIS_H,
    FISH_SCALE, UNDIS2FISH, FISH2UNDIS
)

def _warp_point_opencv(x_, y_, scale, map_center_w, map_center_h):
    # same math as C++ warpPointOpencv
    return x_ * scale + map_center_w, y_ * scale + map_center_h

def warp_undist2fisheye(x, y, fish_scale, K_fish, K_undis, undis_param):
    f_dx = K_fish[0, 0] * fish_scale
    f_dy = K_fish[1, 1] * fish_scale

    large_center_w = K_undis[0, 2]
    large_center_h = K_undis[1, 2]
    fish_center_w = K_fish[0, 2]
    fish_center_h = K_fish[1, 2]

    y_ = (y - large_center_h) / f_dy
    x_ = (x - large_center_w) / f_dx
    r_ = np.sqrt(x_ * x_ + y_ * y_).astype(np.float32)

    ang = np.arctan(r_).astype(np.float32)
    ang2 = ang * ang
    ang3 = ang2 * ang
    ang5 = ang2 * ang3
    ang7 = ang2 * ang5
    ang9 = ang2 * ang7

    ang_dist = ang + undis_param[0]*ang3 + undis_param[1]*ang5 + undis_param[2]*ang7 + undis_param[3]*ang9
    scale = ang_dist / (r_ + 1e-5)

    xx = (x - large_center_w) / fish_scale
    yy = (y - large_center_h) / fish_scale

    return _warp_point_opencv(xx, yy, scale, fish_center_w, fish_center_h)

def build_undistort_maps():
    Kf = intrinsic_fish()
    Ku = intrinsic_undis()

    fisheye_width = Kf[0, 2] * 2.0
    fisheye_height = Kf[1, 2] * 2.0

    map_x = np.zeros((UNDIS_H, UNDIS_W), np.float32)
    map_y = np.zeros((UNDIS_H, UNDIS_W), np.float32)

    for i in range(UNDIS_H):
        for j in range(UNDIS_W):
            x, y = warp_undist2fisheye(j, i, FISH_SCALE, Kf, Ku, UNDIS2FISH)

            # clamp (same as C++)
            x = 0.0 if x < 0 else x
            y = 0.0 if y < 0 else y
            x = (fisheye_width - 1.0) if x >= fisheye_width else x
            y = (fisheye_height - 1.0) if y >= fisheye_height else y

            map_x[i, j] = x
            map_y[i, j] = y

    return map_x, map_y

# Cache maps once (C++ effectively does this once per run)
_MAPS = None

def undistort(img_bgr):
    global _MAPS
    if _MAPS is None:
        _MAPS = build_undistort_maps()
    map_x, map_y = _MAPS
    return cv2.remap(img_bgr, map_x, map_y, cv2.INTER_LINEAR)

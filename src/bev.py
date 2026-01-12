import numpy as np
import cv2
from .config import BIRD_FB_SIZE, BIRD_LR_SIZE

def bird_points_front():
    # C++ init_des_front_points()
    return np.array([
        (136, 85), (256, 85), (536, 85), (656, 85),
        (136,205), (256,205), (536,205), (656,205)
    ], np.float32)

def bird_points_back():
    # C++ init_des_back_points()
    return bird_points_front().copy()

def bird_points_left():
    # C++ init_des_left_points()
    return np.array([
        ( 85,136), (205,136), (926,136), (1046,136),
        ( 85,256), (205,256), (926,256), (1046,256)
    ], np.float32)

def bird_points_right():
    # C++ init_des_right_points()
    return bird_points_left().copy()

def warp_to_bird(undis_bgr, src_pts8, dst_pts8, out_size_wh):
    H, _ = cv2.findHomography(src_pts8, dst_pts8, 0)
    W, Hh = out_size_wh
    warped = cv2.warpPerspective(undis_bgr, H, (W, Hh), flags=cv2.INTER_LINEAR)
    return warped, H

def rotate_deg(img, deg):
    if deg == 0:
        return img
    if deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg == -90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if deg == 180 or deg == -180:
        return cv2.rotate(img, cv2.ROTATE_180)
    # general fallback
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h))

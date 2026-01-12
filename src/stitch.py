import cv2
import numpy as np
from .config import IMAGE_BACK_PIXEL_Y, IMAGE_RIGHT_PIXEL_X

def apply_mask(img_bgr, mask_bgr):
    m = mask_bgr.astype(np.float32) / 255.0
    return (img_bgr.astype(np.float32) * m).astype(np.uint8)

def stitch(front, back, left, right, maskF, maskB, maskL, maskR, car_rgba=None):
    # C++ sizes
    front = cv2.resize(front, (616, 237))
    back  = cv2.resize(back,  (616, 237))
    left  = cv2.resize(left,  (218, 880))
    right = cv2.resize(right, (218, 880))

    maskF = cv2.resize(maskF, (616, 237))
    maskB = cv2.resize(maskB, (616, 237))
    maskL = cv2.resize(maskL, (218, 880))
    maskR = cv2.resize(maskR, (218, 880))

    mf = apply_mask(front, maskF)
    mb = apply_mask(back,  maskB)
    ml = apply_mask(left,  maskL)
    mr = apply_mask(right, maskR)

    total_w = mf.shape[1]
    total_h = ml.shape[0]
    out = np.zeros((total_h, total_w, 3), np.uint8)

    # Left
    out[0:ml.shape[0], 0:ml.shape[1]] = ml

    # Right (add)
    rx = total_w - mr.shape[1]
    roi = out[0:mr.shape[0], rx:rx+mr.shape[1]]
    out[0:mr.shape[0], rx:rx+mr.shape[1]] = cv2.add(roi, mr)

    # Front (add)
    roi = out[0:mf.shape[0], 0:mf.shape[1]]
    out[0:mf.shape[0], 0:mf.shape[1]] = cv2.add(roi, mf)

    # Back (add, offset Y)
    by = total_h - mb.shape[0]
    roi = out[by:by+mb.shape[0], 0:mb.shape[1]]
    out[by:by+mb.shape[0], 0:mb.shape[1]] = cv2.add(roi, mb)

    # Car overlay (alpha blend)
    if car_rgba is not None and car_rgba.shape[2] == 4:
        ch, cw = car_rgba.shape[:2]
        x = (total_w - cw) // 2
        y = (total_h - ch) // 2
        roi = out[y:y+ch, x:x+cw].astype(np.float32)
        fg = car_rgba[:, :, :3].astype(np.float32)
        a = (car_rgba[:, :, 3:4].astype(np.float32) / 255.0)
        out[y:y+ch, x:x+cw] = (a * fg + (1 - a) * roi).astype(np.uint8)

    return out

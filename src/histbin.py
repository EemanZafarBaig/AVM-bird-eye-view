import numpy as np
import cv2

def gamma_contrast(gray_u8, gamma=2.5):
    f = gray_u8.astype(np.float32) / 255.0
    mx = max(float(f.max()), 1e-6)
    f = f / mx
    f = np.power(f, gamma)
    out = np.clip(f * 255.0, 0, 255).astype(np.uint8)
    return out

def hist_binarize(gray_u8):
    # Close equivalent to histogram-based thresholding: use Otsu first
    _, th = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th

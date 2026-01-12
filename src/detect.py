import numpy as np
import cv2
from .histbin import gamma_contrast, hist_binarize

def _sort_8_points(points):
    pts = np.array(points, np.float32)
    pts = pts[np.argsort(pts[:, 1])]         # sort by y
    row1 = pts[:4][np.argsort(pts[:4, 0])]   # x sort
    row2 = pts[4:][np.argsort(pts[4:, 0])]
    return np.vstack([row1, row2]).astype(np.float32)

def find_rectangles(gray_u8, min_area, y_min, y_max, approx_level=10.0):
    th = hist_binarize(gray_u8)
    contours, hier = cv2.findContours(th, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    detected = []
    for cnt in contours:
        rect = cv2.boundingRect(cnt)
        area = rect[2] * rect[3]
        if area < min_area:
            continue

        approx = cv2.approxPolyDP(cnt, approx_level, True)
        if len(approx) != 4:
            continue

        pts = approx.reshape(-1, 2)

        cy = pts[:, 1].mean()
        if not (y_min <= cy <= y_max):
            continue

        detected.append(pts)

    return detected, th

def detect_2x4_board_points(img_bgr, max_sz=20000, fish_scale=0.5, debug_prefix=None):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    y_min = int(0.2 * h)
    y_max = int(0.7 * h)

    min_area = int(max_sz * (fish_scale ** 2))
    approx_level = float(10.0 * fish_scale)

    g = gamma_contrast(gray, gamma=2.5)

    rects, th = find_rectangles(g, min_area, y_min, y_max, approx_level=approx_level)

    # fallback (like C++ adaptive threshold)
    if len(rects) == 0:
        th2 = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 401, 5)
        contours, _ = cv2.findContours(th2, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        rects = []
        for cnt in contours:
            rect = cv2.boundingRect(cnt)
            area = rect[2] * rect[3]
            if area < min_area:
                continue
            approx = cv2.approxPolyDP(cnt, approx_level, True)
            if len(approx) != 4:
                continue
            pts = approx.reshape(-1, 2)
            cy = pts[:, 1].mean()
            if y_min <= cy <= y_max:
                rects.append(pts)
        th = th2

    # We need 2 rectangles (2x4 board = 8 corners). Many scenes give multiple quads; pick best 2 by area.
    if len(rects) < 2:
        return None, (g, th)

    areas = [cv2.contourArea(r.astype(np.int32)) for r in rects]
    top2_idx = np.argsort(areas)[-2:]
    pts8 = np.vstack([rects[top2_idx[0]], rects[top2_idx[1]]]).astype(np.float32)

    # subpix refinement on original gray (same intent as cornerSubPix)
    term = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 30, 0.1)
    pts8_ref = cv2.cornerSubPix(gray, pts8.copy(), (9, 9), (-1, -1), term)

    pts8_sorted = _sort_8_points(pts8_ref)

    return pts8_sorted, (g, th)

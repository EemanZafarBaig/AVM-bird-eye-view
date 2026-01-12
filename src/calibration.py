import cv2
import numpy as np

def order_quad(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)

    return np.array([
        pts[np.argmin(s)],  # TL
        pts[np.argmin(d)],  # TR
        pts[np.argmax(s)],  # BR
        pts[np.argmax(d)],  # BL
    ], dtype=np.float32)

def detect_square_markers(img_bgr, debug_dir=None, name="cam"):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Adaptive threshold works best for workshop lighting
    bw = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 5
    )

    # Remove noise
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 3000:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) != 4:
            continue

        x, y, w, h = cv2.boundingRect(approx)
        aspect = w / float(h)

        if 0.75 < aspect < 1.25:
            candidates.append(approx.reshape(-1, 2))

    if len(candidates) < 2:
        raise RuntimeError(f"No square-like markers detected for {name}")

    # Sort by X (left to right)
    candidates.sort(key=lambda c: np.mean(c[:, 0]))

    quads = []
    for quad in candidates[:2]:
        quads.append(order_quad(quad))

    # Combine into 8 points
    pts = np.vstack(quads)

    # Debug visualization
    if debug_dir is not None:
        vis = img_bgr.copy()
        for p in pts:
            cv2.circle(vis, tuple(p.astype(int)), 6, (0, 0, 255), -1)
        cv2.imwrite(str(debug_dir / f"{name}_detected_if_markers.jpg"), vis)
        cv2.imwrite(str(debug_dir / f"{name}_binary.jpg"), bw)

    return pts

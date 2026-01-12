import cv2
from src.config import (
    BUILD, IMG_FRONT, IMG_BACK, IMG_LEFT, IMG_RIGHT,
    MASK_FRONT, MASK_BACK, MASK_LEFT, MASK_RIGHT,
    CAR_PNG, BIRD_FB_SIZE, BIRD_LR_SIZE
)
from src.undistort import undistort
from src.detect import detect_2x4_board_points
from src.bev import (
    bird_points_front, bird_points_back, bird_points_left, bird_points_right,
    warp_to_bird, rotate_deg
)
from src.stitch import stitch

def imread_or_fail(p, flags=cv2.IMREAD_COLOR):
    img = cv2.imread(str(p), flags)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {p}")
    return img

def main():
    BUILD.mkdir(exist_ok=True)

    # 1) Read inputs
    f = imread_or_fail(IMG_FRONT)
    b = imread_or_fail(IMG_BACK)
    l = imread_or_fail(IMG_LEFT)
    r = imread_or_fail(IMG_RIGHT)

    # 2) Undistort (polynomial remap)
    f_u = undistort(f)
    b_u = undistort(b)
    l_u = undistort(l)
    r_u = undistort(r)

    cv2.imwrite(str(BUILD / "front_undis.jpg"), f_u)
    cv2.imwrite(str(BUILD / "back_undis.jpg"),  b_u)
    cv2.imwrite(str(BUILD / "left_undis.jpg"),  l_u)
    cv2.imwrite(str(BUILD / "right_undis.jpg"), r_u)

    # 3) Detect 2x4 board (8 points) on ORIGINAL fisheye image, then map the same points on undistorted?
    # In your C++ you detect on fisheye, then warp points into undist coords.
    # Here we simplify: detect on undistorted directly (more stable).
    # If you want the exact C++ mapping step, I can add it next.
    f_pts, (f_con, f_th) = detect_2x4_board_points(f_u, debug_prefix="front")
    b_pts, (b_con, b_th) = detect_2x4_board_points(b_u, debug_prefix="back")
    l_pts, (l_con, l_th) = detect_2x4_board_points(l_u, debug_prefix="left")
    r_pts, (r_con, r_th) = detect_2x4_board_points(r_u, debug_prefix="right")

    if f_pts is None or b_pts is None or l_pts is None or r_pts is None:
        raise RuntimeError("Corner detection failed for one or more cameras (need visible 2x4 pattern).")

    # Debug saves
    cv2.imwrite(str(BUILD / "front_img_contrast.jpg"), f_con)
    cv2.imwrite(str(BUILD / "front_img_thresh.jpg"), f_th)
    cv2.imwrite(str(BUILD / "back_img_contrast.jpg"), b_con)
    cv2.imwrite(str(BUILD / "back_img_thresh.jpg"), b_th)
    cv2.imwrite(str(BUILD / "left_img_contrast.jpg"), l_con)
    cv2.imwrite(str(BUILD / "left_img_thresh.jpg"), l_th)
    cv2.imwrite(str(BUILD / "right_img_contrast.jpg"), r_con)
    cv2.imwrite(str(BUILD / "right_img_thresh.jpg"), r_th)

    # 4) Warp to bird views
    bird_f, Hf = warp_to_bird(f_u, f_pts, bird_points_front(), BIRD_FB_SIZE)
    bird_b, Hb = warp_to_bird(b_u, b_pts, bird_points_back(),  BIRD_FB_SIZE)
    bird_l, Hl = warp_to_bird(l_u, l_pts, bird_points_left(),  BIRD_LR_SIZE)
    bird_r, Hr = warp_to_bird(r_u, r_pts, bird_points_right(), BIRD_LR_SIZE)

    cv2.imwrite(str(BUILD / "bird_front.jpg"), bird_f)
    cv2.imwrite(str(BUILD / "bird_back.jpg"),  bird_b)
    cv2.imwrite(str(BUILD / "bird_left.jpg"),  bird_l)
    cv2.imwrite(str(BUILD / "bird_right.jpg"), bird_r)

    # 5) Rotate like C++ (front 0, back 180, left 90, right -90)
    bird_f2 = rotate_deg(bird_f, 0)
    bird_b2 = rotate_deg(bird_b, 180)
    bird_l2 = rotate_deg(bird_l, 90)
    bird_r2 = rotate_deg(bird_r, -90)

    cv2.imwrite(str(BUILD / "bird_front_2.jpg"), bird_f2)
    cv2.imwrite(str(BUILD / "bird_back_2.jpg"),  bird_b2)
    cv2.imwrite(str(BUILD / "bird_left_2.jpg"),  bird_l2)
    cv2.imwrite(str(BUILD / "bird_right_2.jpg"), bird_r2)

    # 6) Stitch using masks + car overlay
    mF = imread_or_fail(MASK_FRONT)
    mB = imread_or_fail(MASK_BACK)
    mL = imread_or_fail(MASK_LEFT)
    mR = imread_or_fail(MASK_RIGHT)

    car = None
    if CAR_PNG.exists():
        car = cv2.imread(str(CAR_PNG), cv2.IMREAD_UNCHANGED)

    out = stitch(bird_f2, bird_b2, bird_l2, bird_r2, mF, mB, mL, mR, car_rgba=car)
    cv2.imwrite(str(BUILD / "stitched_result_with_su7.jpg"), out)

    print("[OK] build/stitched_result_with_su7.jpg")

if __name__ == "__main__":
    main()

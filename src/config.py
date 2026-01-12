import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
BUILD = ROOT / "build"

# Input images (same filenames as repo README)
IMG_FRONT = ASSETS / "images" / "front.png"
IMG_BACK  = ASSETS / "images" / "back.png"
IMG_LEFT  = ASSETS / "images" / "left.png"
IMG_RIGHT = ASSETS / "images" / "right.png"

# Masks (repo uses mask-based blending)
MASK_FRONT = ASSETS / "masks" / "maskFront.jpg"
MASK_BACK  = ASSETS / "masks" / "maskBack.jpg"
MASK_LEFT  = ASSETS / "masks" / "maskLeft.jpg"
MASK_RIGHT = ASSETS / "masks" / "maskRight.jpg"

# Car overlay (optional)
CAR_PNG = ASSETS / "car" / "su7.png"

# -------------------------------
# Camera model constants (from repo README / your C++ file)
# -------------------------------
FISH_W, FISH_H = 1280.0, 960.0
DX, DY = 3.0, 3.0
FOCAL_LENGTH = 910.0

FISH_SCALE = 0.5
UNDIS_SCALE = 1.55

# The repo describes polynomial model:
# θ_distorted = θ_undistorted + k1 θ^3 + k2 θ^5 + k3 θ^7 + k4 θ^9 :contentReference[oaicite:2]{index=2}
# In your pasted C++: g_fish2undis_params = { -0.05611147, -0.05377447, 0.0115717, 0.0030788 }
FISH2UNDIS = np.array([-0.05611147, -0.05377447, 0.0115717, 0.0030788], dtype=np.float32)

# In your pasted C++ Undistort::m_undis2fish_params = { 0.18238692, -0.08579553, 0.03366532, -0.00561911 }
UNDIS2FISH = np.array([0.18238692, -0.08579553, 0.03366532, -0.00561911], dtype=np.float32)

# Intrinsics (same as C++)
def intrinsic_fish():
    return np.array([
        [FOCAL_LENGTH / DX, 0.0, FISH_W / 2.0],
        [0.0, FOCAL_LENGTH / DY, FISH_H / 2.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

def intrinsic_undis():
    return np.array([
        [(FOCAL_LENGTH / DX) * FISH_SCALE, 0.0, (FISH_W / 2.0) * UNDIS_SCALE],
        [0.0, (FOCAL_LENGTH / DY) * FISH_SCALE, (FISH_H / 2.0) * UNDIS_SCALE],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

UNDIS_W = int(UNDIS_SCALE * FISH_W)
UNDIS_H = int(UNDIS_SCALE * FISH_H)

# Output sizes listed in README (bird front/back 792x305, left/right 1131x281) :contentReference[oaicite:3]{index=3}
BIRD_FB_SIZE = (792, 305)   # (W,H)
BIRD_LR_SIZE = (1131, 281)

# Stitch constants from your C++ snippet
IMAGE_BACK_PIXEL_Y = 643
IMAGE_RIGHT_PIXEL_X = 398

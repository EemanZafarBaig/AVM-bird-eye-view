# AVM-bird-eye-view

# 360° Surround View / Around View Monitor (AVM) – Python

A **production-grade 360° Surround View (Bird’s-Eye View) system** implemented in Python using OpenCV.  
This project converts **four fisheye camera images** (front, rear, left, right) into a seamless top-down view around a vehicle, following **OEM automotive AVM calibration principles**.

Unlike simplified demos, this system mirrors **real automotive DVR / AVM pipelines**, including fisheye geometry, ground-marker calibration, and seam-aware stitching.

---

## Features

- 360° **Bird’s-Eye View (BEV)** generation  
- Supports **4 fisheye cameras** (Front / Back / Left / Right)  
- **Polynomial fisheye camera model** (industrial-style)  
- **Ground marker–based calibration** (IF square patterns)  
- Automatic detection with **manual fallback** (OEM-style)  
- **Perspective homography** per camera  
- Seam-aware **mask-based stitching**  
- Vehicle overlay support (RGBA PNG)  
- Modular, extensible Python codebase  

---

## Design Philosophy

This project is designed to behave like **real automotive AVM systems**, not simplified demos.

Key principles:
- Marker detection is performed on **original fisheye images**
- Detected points are mapped into **undistorted space**
- Homographies are computed using **undistorted geometry**
- Side and rear cameras support **assisted calibration**
- Stitching uses **predefined blending masks**

This approach matches how AVM is implemented in:
- Automotive DVRs  
- Parking assist systems  
- Fleet safety platforms  
- Industrial vehicles and robotics  

---

## Calibration Method

### Ground Reference

Calibration uses **printed square IF markers** placed on the ground around the vehicle.  
Each camera observes **two square markers**, producing **8 reference points per camera**.

### Detection Strategy

- Adaptive thresholding  
- Contour + quadrilateral validation  
- Consistent corner ordering  
- Automatic detection where possible  
- Manual fallback when visibility is limited  

> This behavior is expected and normal in real AVM systems.

---

## Processing Pipeline

```text
Fisheye Image
    ↓
Marker Detection (fisheye space)
    ↓
Fisheye → Undistorted Point Mapping (polynomial model)
    ↓
Perspective Homography
    ↓
Bird’s-Eye View Generation
    ↓
Rotation Alignment
    ↓
Masked Stitching
    ↓
360° Surround View Output

```

##  Project Structure

```bash
avm_py/
├── assets/
│   ├── images/        # fisheye input images
│   ├── masks/         # seam blending masks
│   └── car/           # vehicle overlay PNG
├── src/
│   ├── config.py      # camera & geometry parameters
│   ├── undistort.py   # fisheye undistortion + point mapping
│   ├── calibration.py # square marker detection
│   ├── bev.py         # homography & BEV transform
│   └── stitch.py      # masked image stitching
├── build/             # generated outputs
└── run.py             # end-to-end pipeline

```
## Getting Started

Requirements
```text
Python 3.8+

OpenCV

NumPy

Install dependencies:
```
```bash
pip install opencv-python numpy
```
Run the Pipeline

```bash
python run.py
```

All intermediate results and the final stitched image are saved in the build/ directory.

##  Outputs

The pipeline generates:

- Undistorted camera images

- Marker detection debug images

- Individual bird’s-eye projections

- Final stitched 360° surround view with vehicle overlay

These outputs help validate calibration accuracy and seam alignment.

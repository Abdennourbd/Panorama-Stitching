# Panorama Stitching with Homography

Computer vision project that builds a **panorama** from overlapping images using **SIFT feature matching**, **homography estimation (RANSAC)**, and **linear alpha blending**.

## Features

- SIFT keypoint detection and Brute-Force matching with Lowe's ratio test
- Homography estimation via `cv2.findHomography` + RANSAC
- Perspective warping onto a shared canvas
- Seamless linear alpha blending over the overlap region
- Automatic black-border trimming
- Interactive homography demo (click 4 points to warp a book cover)

## Demo

Final stitched panorama (5 overlapping photos):

![Final panorama](panorama_final.jpg)

## Project Structure

```
TP2_Homography_Stitching/
├── exo2.py               # Main panorama stitcher (multi-image, CLI args)
├── stitch_steps.py       # Same pipeline, step-by-step visualization
├── stitcher_auto.py      # OpenCV built-in Stitcher (one-line alternative)
├── homography1.py        # Interactive homography warp (book cover demo)
├── pic1.jpg ... pic5.jpg # Input overlapping photos
├── book1.jpg             # Input for the homography demo
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.8+.

## Usage

```bash
# Custom panorama stitching
python exo2.py pic1.jpg pic2.jpg pic3.jpg pic4.jpg pic5.jpg

# Step-by-step visualization of the same pipeline
python stitch_steps.py pic1.jpg pic2.jpg pic3.jpg pic4.jpg pic5.jpg

# OpenCV built-in stitcher
python stitcher_auto.py pic1.jpg pic2.jpg pic3.jpg pic4.jpg pic5.jpg

# Interactive homography: click 4 corners of the book cover
python homography1.py
```

The custom stitcher saves the result to `panorama_final.jpg`.

## How It Works

1. **Detect** — SIFT keypoints are extracted from each image (gray scale).
2. **Match** — Brute-Force k-NN matching with Lowe's ratio test (`0.75`) finds correspondences between consecutive images.
3. **Estimate** — `cv2.findHomography` with RANSAC fits a homography matrix from the matched point pairs, robust to outliers.
4. **Warp** — the right image is warped with `cv2.warpPerspective` onto a canvas the size of the left image.
5. **Blend** — an alpha mask that fades linearly across the overlap eliminates the visible seam.
6. **Trim** — rows/columns that are entirely black are cropped away.

## Dependencies

- `opencv-python`
- `numpy`
- `matplotlib`

import cv2
import sys

def show(title, img, max_w=1280, max_h=700):
    """Resize image to fit screen then display it."""
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    img = cv2.resize(img, (int(w * scale), int(h * scale)))
    cv2.imshow(title, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Load images
images = [cv2.imread(p) for p in sys.argv[1:]]
if len(images) < 2 or any(img is None for img in images):
    print("Usage: python stitcher_auto.py img1.jpg img2.jpg [img3.jpg ...]")
    sys.exit(1)

print(f"Stitching {len(images)} images...")

stitcher = cv2.Stitcher.create(cv2.Stitcher_PANORAMA)

status, panorama = stitcher.stitch(images)

# Status codes:
if status != cv2.Stitcher_OK:
    errors = {1: "Need more images / not enough overlap",
              2: "Homography estimation failed",
              3: "Camera parameter adjustment failed"}
    print(f"Stitching failed: {errors.get(status, f'unknown error {status}')}")
    sys.exit(1)

cv2.imwrite("panorama_auto.jpg", panorama)
print("Done! Saved → panorama_auto.jpg")
show("Final Panorama — press any key to exit", panorama)
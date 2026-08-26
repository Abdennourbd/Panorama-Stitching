import cv2
import numpy as np
import sys

def show(title, img, max_w=1280, max_h=700):
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    cv2.imshow(title, cv2.resize(img, (int(w * scale), int(h * scale))))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def trim(frame):
    while frame.size > 0:
        if   not np.sum(frame[0]):     frame = frame[1:]     # black top row
        elif not np.sum(frame[-1]):    frame = frame[:-1]    # black bottom row
        elif not np.sum(frame[:, 0]):  frame = frame[:, 1:]  # black left col
        elif not np.sum(frame[:, -1]): frame = frame[:, :-1] # black right col
        else: break
    return frame

def stitch_pair(img_l, img_r):

    sift = cv2.SIFT_create()

    kpl, desl = sift.detectAndCompute(cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY), None)
    kpr, desr = sift.detectAndCompute(cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY), None)

    good = [m for m, n in cv2.BFMatcher().knnMatch(desr, desl, k=2)
            if m.distance < 0.75 * n.distance]

    if len(good) < 10:
        raise RuntimeError(f"Not enough matches: {len(good)}/10")

    src_pts = np.float32([kpr[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kpl[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    canvas_w = img_l.shape[1] + img_r.shape[1]
    canvas_h = img_l.shape[0]
    dst = cv2.warpPerspective(img_r, M, (canvas_w, canvas_h))

    left_canvas = np.zeros_like(dst)
    left_canvas[0:img_l.shape[0], 0:img_l.shape[1]] = img_l

    left_mask  = (cv2.cvtColor(left_canvas, cv2.COLOR_BGR2GRAY) > 0).astype(np.float32)
    right_mask = (cv2.cvtColor(dst,         cv2.COLOR_BGR2GRAY) > 0).astype(np.float32)
    overlap    = left_mask * right_mask  # 1 where both images exist

    overlap_cols = np.where(overlap.any(axis=0))[0]
    alpha = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    if len(overlap_cols) > 0:
        x0, x1 = overlap_cols[0], overlap_cols[-1]
        span = max(x1 - x0, 1)
        for col in range(x0, x1 + 1):
            alpha[:, col] = 1.0 - (col - x0) / span

    alpha = np.where((left_mask > 0) & (overlap == 0), 1.0, alpha)

    alpha3 = np.stack([alpha, alpha, alpha], axis=2)
    blended = (alpha3 * left_canvas + (1.0 - alpha3) * dst).astype(np.uint8)

    both_empty = ((left_mask + right_mask) == 0)
    blended[both_empty] = 0

    return trim(blended) 


images = [cv2.imread(p) for p in sys.argv[1:]]
if len(images) < 2 or any(img is None for img in images):
    print("Usage: python exo2.py img1.jpg img2.jpg [img3.jpg ...]")
    sys.exit(1)

sift = cv2.SIFT_create()
kp_tiles = []
target_h = 600

for i, img in enumerate(images):
    kp, _ = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
    tile   = cv2.drawKeypoints(img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    h, w   = tile.shape[:2]
    tile   = cv2.resize(tile, (int(w * target_h / h), target_h))
    kp_tiles.append(tile)

show("SIFT keypoints — all images (press any key)", np.hstack(kp_tiles))

panorama = images[0]
for i, img in enumerate(images[1:], start=1):
    print(f"Stitching image {i+1}/{len(images)} ...")
    panorama = stitch_pair(panorama, img)

cv2.imwrite("panorama_final.jpg", panorama)
show("FINAL PANORAMA — press any key to exit", panorama)
print("Done! Saved → panorama_final.jpg")
cv2.destroyAllWindows()
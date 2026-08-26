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
        if   not np.sum(frame[0]):     frame = frame[1:]
        elif not np.sum(frame[-1]):    frame = frame[:-1]
        elif not np.sum(frame[:, 0]):  frame = frame[:, 1:]
        elif not np.sum(frame[:, -1]): frame = frame[:, :-1]
        else: break
    return frame

def stitch_pair(img_l, img_r, pair_label):
    sift = cv2.SIFT_create()
    kpl, desl = sift.detectAndCompute(cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY), None)
    kpr, desr = sift.detectAndCompute(cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY), None)

    good = [m for m, n in cv2.BFMatcher().knnMatch(desr, desl, k=2)
            if m.distance < 0.75 * n.distance]

    if len(good) < 10:
        raise RuntimeError(f"Not enough matches: {len(good)}/10")

    target_h = 400
    kp_l = cv2.drawKeypoints(img_l, kpl, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    kp_r = cv2.drawKeypoints(img_r, kpr, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    def resize_h(img, h):
        ratio = h / img.shape[0]
        return cv2.resize(img, (int(img.shape[1] * ratio), h))
    kp_l = resize_h(kp_l, target_h)
    kp_r = resize_h(kp_r, target_h)

    cv2.putText(kp_l, "LEFT",  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
    cv2.putText(kp_r, "RIGHT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
    show(f"[{pair_label}] STEP 1 — SIFT keypoints | L:{len(kpl)} R:{len(kpr)} pts", np.hstack([kp_l, kp_r]))

    match_vis = cv2.drawMatches(img_r, kpr, img_l, kpl, good, None,
                                matchColor=(0, 255, 0), flags=2)
    cv2.putText(match_vis, f"{len(good)} good matches", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    show(f"[{pair_label}] STEP 2 — Feature matches ({len(good)} kept)", match_vis)

    src_pts = np.float32([kpr[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kpl[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    inliers = int(mask.sum())
    
    match_mask = mask.ravel().tolist()
    inlier_vis = cv2.drawMatches(img_r, kpr, img_l, kpl, good, None,
                                 matchColor=(0, 255, 0),
                                 matchesMask=match_mask, flags=2)
    cv2.putText(inlier_vis, f"{inliers} inliers after RANSAC", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 100, 255), 2)
    show(f"[{pair_label}] STEP 3 — RANSAC inliers ({inliers}/{len(good)})", inlier_vis)

    canvas_w = img_l.shape[1] + img_r.shape[1]
    canvas_h = img_l.shape[0]
    dst = cv2.warpPerspective(img_r, M, (canvas_w, canvas_h))

    show(f"[{pair_label}] STEP 4 — Warped right image on canvas", dst)

    left_canvas = np.zeros_like(dst)
    left_canvas[0:img_l.shape[0], 0:img_l.shape[1]] = img_l

    left_mask  = (cv2.cvtColor(left_canvas, cv2.COLOR_BGR2GRAY) > 0).astype(np.float32)
    right_mask = (cv2.cvtColor(dst,         cv2.COLOR_BGR2GRAY) > 0).astype(np.float32)
    overlap    = left_mask * right_mask

    overlap_cols = np.where(overlap.any(axis=0))[0]
    alpha = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    if len(overlap_cols) > 0:
        x0, x1 = overlap_cols[0], overlap_cols[-1]
        span = max(x1 - x0, 1)
        for col in range(x0, x1 + 1):
            alpha[:, col] = 1.0 - (col - x0) / span
    alpha = np.where((left_mask > 0) & (overlap == 0), 1.0, alpha)

    alpha3  = np.stack([alpha, alpha, alpha], axis=2)
    blended = (alpha3 * left_canvas + (1.0 - alpha3) * dst).astype(np.uint8)
    both_empty = ((left_mask + right_mask) == 0)
    blended[both_empty] = 0
    result = trim(blended)

    show(f"[{pair_label}] STEP 6 — Stitched result for this pair", result)

    return result


images = [cv2.imread(p) for p in sys.argv[1:]]
if len(images) < 2 or any(img is None for img in images):
    print("Usage: python stitch_steps.py img1.jpg img2.jpg [img3.jpg ...]")
    sys.exit(1)

sift = cv2.SIFT_create()
kp_tiles = []
for img in images:
    kp, _ = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
    tile   = cv2.drawKeypoints(img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    h, w   = tile.shape[:2]
    tile   = cv2.resize(tile, (int(w * 300 / h), 300))
    kp_tiles.append(tile)
show("ALL IMAGES — SIFT keypoints (press any key)", np.hstack(kp_tiles))

panorama = images[0]
for i, img in enumerate(images[1:], start=1):
    print(f"\nStitching image {i+1}/{len(images)} ...")
    panorama = stitch_pair(panorama, img, pair_label=f"Pair {i}/{len(images)-1}")

cv2.imwrite("panorama_final.jpg", panorama)
show("FINAL PANORAMA — press any key to exit", panorama)
print("Done! Saved → panorama_final.jpg")
cv2.destroyAllWindows()
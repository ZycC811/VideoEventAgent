import cv2
import numpy as np


def camera_affine(prev, current, prev_boxes):
    a = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    mask = np.full(a.shape, 255, np.uint8)
    for box in prev_boxes:
        x1, y1, x2, y2 = np.round(box).astype(int)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)
    points = cv2.goodFeaturesToTrack(a, maxCorners=300, qualityLevel=0.01, minDistance=10, mask=mask)
    if points is None or len(points) < 20:
        return None, {"valid": False, "reason": "too_few_background_features"}
    target, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    if target is None:
        return None, {"valid": False, "reason": "flow_failed"}
    keep = status.ravel() == 1
    src = points[keep].reshape(-1, 2)
    dst = target[keep].reshape(-1, 2)
    if len(src) < 20:
        return None, {"valid": False, "reason": "too_few_matches"}
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    ratio = float(inliers.mean()) if inliers is not None else 0
    valid = matrix is not None and ratio >= 0.5 and int(inliers.sum()) >= 20
    return (matrix if valid else None), {
        "valid": valid,
        "background_matches": len(src),
        "inlier_ratio": ratio,
    }

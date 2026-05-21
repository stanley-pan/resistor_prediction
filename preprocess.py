"""
image preprocessing pipeline for resistor band detection

call preprocess_for_detection(img_path) before yolo inference to normalize
lighting + isolate resistor body from full-frame photos
"""

import cv2
import numpy as np
from pathlib import Path


def normalize_lighting(img: np.ndarray) -> np.ndarray:
    """
    normalize lighting via clahe on lab l-channel + gray world white balance

    param:
        input:
            img: bgr image as np.ndarray uint8
        output:
            np.ndarray: corrected bgr image, same dtype + shape
    """
    # clahe on l channel in lab
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # gray world: scale each channel so its mean equals overall mean
    img_float = img.astype(np.float32)
    mean_b = np.mean(img_float[:, :, 0])
    mean_g = np.mean(img_float[:, :, 1])
    mean_r = np.mean(img_float[:, :, 2])
    overall_mean = (mean_b + mean_g + mean_r) / 3.0

    if mean_b > 0:
        img_float[:, :, 0] *= overall_mean / mean_b
    if mean_g > 0:
        img_float[:, :, 1] *= overall_mean / mean_g
    if mean_r > 0:
        img_float[:, :, 2] *= overall_mean / mean_r

    return np.clip(img_float, 0, 255).astype(np.uint8)


def crop_resistor_body(img: np.ndarray, margin_ratio: float = 0.15) -> np.ndarray:
    """
    heuristic crop isolating resistor body from full-frame photo

    hsv-threshold for beige/tan body → largest horizontal contour → padded crop
    falls back to center crop (removing margin_ratio per side), then full image

    param:
        input:
            img: bgr image as np.ndarray
            margin_ratio: fraction of each edge removed in fallback center crop
        output:
            np.ndarray: cropped bgr image, always non-none w/ positive area
    """
    h, w = img.shape[:2]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # beige/tan body: h ~10-30°, moderate s, high v
    lower = np.array([10,  30, 100], dtype=np.uint8)
    upper = np.array([30, 150, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    # morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_box = None
    best_area = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        # keep only roughly horizontal blobs (width > 2 * height)
        if cw > 2 * ch and area > best_area:
            best_area = area
            best_box = (x, y, cw, ch)

    if best_box is not None:
        x, y, cw, ch = best_box
        pad_x = int(cw * 0.15)
        pad_y = int(ch * 0.40)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + cw + pad_x)
        y2 = min(h, y + ch + pad_y)
        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            return crop

    # fallback: center crop
    mx = int(w * margin_ratio)
    my = int(h * margin_ratio)
    x1, y1 = mx, my
    x2, y2 = w - mx, h - my
    if x2 > x1 and y2 > y1:
        return img[y1:y2, x1:x2]

    return img


def segment_bands_from_crop(crop: np.ndarray) -> np.ndarray:
    """
    isolate band region from resistor body crop by keeping center 70% horizontally

    discards end caps (outer 15% each side)

    param:
        input:
            crop: bgr crop of resistor body as np.ndarray
        output:
            np.ndarray: center-strip crop containing band region
    """
    h, w = crop.shape[:2]
    margin = int(w * 0.15)          # 15% from each end
    x1 = margin
    x2 = w - margin
    if x2 > x1:
        return crop[:, x1:x2]
    return crop


def preprocess_for_detection(img_path: str) -> np.ndarray:
    """
    full preprocessing pipeline: load → normalize_lighting → crop_resistor_body

    param:
        input:
            img_path: path to input image
        output:
            np.ndarray: preprocessed bgr crop ready for yolo inference
    """
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    img = normalize_lighting(img)
    img = crop_resistor_body(img)
    return img


def get_crop_coords(img: np.ndarray, margin_ratio: float = 0.15) -> tuple[int, int, int, int]:
    """
    return (x1, y1, x2, y2) coords of resistor body crop in original image space

    mirrors crop_resistor_body logic but returns coords instead of array —
    used for label coordinate remapping in pseudo_label

    param:
        input:
            img: bgr image as np.ndarray
            margin_ratio: fallback center-crop edge fraction
        output:
            tuple: (x1, y1, x2, y2) pixel coords in original image space
    """
    h, w = img.shape[:2]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([10,  30, 100], dtype=np.uint8)
    upper = np.array([30, 150, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_box = None
    best_area = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw > 2 * ch and area > best_area:
            best_area = area
            best_box = (x, y, cw, ch)

    if best_box is not None:
        x, y, cw, ch = best_box
        pad_x = int(cw * 0.15)
        pad_y = int(ch * 0.40)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + cw + pad_x)
        y2 = min(h, y + ch + pad_y)
        if x2 > x1 and y2 > y1:
            return x1, y1, x2, y2

    # fallback center crop
    mx = int(w * margin_ratio)
    my = int(h * margin_ratio)
    x1, y1 = mx, my
    x2, y2 = w - mx, h - my
    if x2 > x1 and y2 > y1:
        return x1, y1, x2, y2

    return 0, 0, w, h

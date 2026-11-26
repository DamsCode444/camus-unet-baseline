"""Baseline resizing and intensity scaling; masks retain categorical labels."""
import cv2
import numpy as np


def preprocess(image, mask, size=(256,256)):
    height, width = map(int, size)
    if height % 32 or width % 32:
        raise ValueError("U-Net 1 requires dimensions divisible by 32")
    image = cv2.resize(image, (width,height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    low, high = float(image.min()), float(image.max())
    image = (image-low) / max(high-low, 1e-8)
    mask = cv2.resize(mask.astype(np.uint8), (width,height), interpolation=cv2.INTER_NEAREST)
    if not np.isfinite(image).all() or not np.isin(mask,[0,1,2,3]).all():
        raise ValueError("Invalid preprocessed image or mask")
    return image[None,...], mask

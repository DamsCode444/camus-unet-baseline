"""Frozen paired affine augmentation: rotation +/-10 degrees and translation +/-3%."""
import cv2
import numpy as np


def paired_affine(image, mask, rng, degrees=10., translate=.03):
    height, width = mask.shape
    angle = rng.uniform(-degrees,degrees)
    transform = cv2.getRotationMatrix2D(((width-1)/2,(height-1)/2),angle,1.)
    transform[:,2] += [rng.uniform(-translate,translate)*width,
                       rng.uniform(-translate,translate)*height]
    x = cv2.warpAffine(image[0],transform,(width,height),flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    y = cv2.warpAffine(mask,transform,(width,height),flags=cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return x[None,...], y

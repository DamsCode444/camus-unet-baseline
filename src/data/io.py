"""Read CAMUS files on their native physical grid, following the release notebook."""
from pathlib import Path
import numpy as np
import SimpleITK as sitk

def read_configuration(path):
    result = {}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if ':' in line:
            key, value = line.split(':', 1)
            result[key.strip()] = value.strip()
    return result

def read_pair(image_path, mask_path):
    for path in (image_path, mask_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f'Missing annotated file: {path}')
    image, mask = sitk.ReadImage(str(image_path)), sitk.ReadImage(str(mask_path))
    if image.GetSize() != mask.GetSize():
        raise ValueError(f'Shape mismatch: {image_path}')
    for method in ('GetSpacing', 'GetOrigin', 'GetDirection'):
        if not np.allclose(getattr(image, method)(), getattr(mask, method)(), atol=1e-6, rtol=0):
            raise ValueError(f'Physical geometry mismatch ({method}): {image_path}')
    x = np.squeeze(sitk.GetArrayFromImage(image)).astype(np.float32)
    raw = np.squeeze(sitk.GetArrayFromImage(mask))
    if x.ndim != 2 or raw.ndim != 2 or not np.isfinite(x).all() or not np.isfinite(raw).all():
        raise ValueError(f'Expected finite annotated 2D arrays: {image_path}')
    if not np.array_equal(raw, np.rint(raw)) or not np.isin(raw, [0, 1, 2, 3]).all():
        raise ValueError(f'Unexpected mask label encoding: {mask_path}')
    spacing = image.GetSpacing()
    return x, raw.astype(np.uint8), {'spacing_y_mm': float(spacing[1]), 'spacing_x_mm': float(spacing[0]),
           'origin': image.GetOrigin(), 'direction': image.GetDirection()}
"""Per-image overlap and pixel-centre surface metrics on the native physical grid."""
import numpy as np
from scipy import ndimage

METRICS = ("dice", "iou", "precision", "recall", "hd95_mm", "assd_mm")
TARGETS = {"lv_cavity": (1,), "lv_myocardium": (2,), "left_atrium": (3,),
           "lv_epicardial_region": (1, 2)}
PRIMARY_TARGETS = ("lv_cavity", "lv_myocardium", "left_atrium")


def binary_metrics(prediction, truth, spacing_yx):
    prediction, truth = np.asarray(prediction, bool), np.asarray(truth, bool)
    if prediction.ndim != 2 or prediction.shape != truth.shape:
        raise ValueError("Metrics require equal native 2D shapes")
    spacing = np.asarray(spacing_yx, dtype=float)
    if spacing.shape != (2,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Expected positive (row_mm, column_mm) spacing")
    npred, ntruth = int(prediction.sum()), int(truth.sum())
    tp = int((prediction & truth).sum())
    result = {"tp": tp, "fp": npred-tp, "fn": ntruth-tp,
              "pred_pixels": npred, "truth_pixels": ntruth}
    if npred == 0 and ntruth == 0:
        return {**result, **{k: 1. for k in METRICS[:4]},
                "hd95_mm": 0., "assd_mm": 0., "surface_status": "both_empty"}
    result.update(dice=2*tp/(npred+ntruth), iou=tp/(npred+ntruth-tp),
                  precision=tp/npred if npred else 0., recall=tp/ntruth if ntruth else 0.)
    if not npred or not ntruth:
        return {**result, "hd95_mm": float("inf"), "assd_mm": float("inf"),
                "surface_status": "one_empty"}
    structure = ndimage.generate_binary_structure(2, 1)  # 4-connected erosion.
    ps = prediction & ~ndimage.binary_erosion(prediction, structure, border_value=0)
    ts = truth & ~ndimage.binary_erosion(truth, structure, border_value=0)
    to_truth = ndimage.distance_transform_edt(~ts, sampling=spacing)[ps]
    to_prediction = ndimage.distance_transform_edt(~ps, sampling=spacing)[ts]
    result.update(hd95_mm=float(max(np.percentile(to_truth, 95), np.percentile(to_prediction, 95))),
                  assd_mm=float((to_truth.sum()+to_prediction.sum())/(to_truth.size+to_prediction.size)),
                  surface_status="ok")
    return result


def summarize(frame, groups):
    """Keep infinite distance failures in means; never silently drop failed surfaces."""
    rows = []
    for keys, group in frame.groupby(groups, sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(groups, keys))
        row.update(n_images=len(group), n_patients=group.patient.nunique(),
                   surface_failure_count=int((group.surface_status == "one_empty").sum()))
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            if np.isnan(values).any():
                raise ValueError("Unexpected NaN metric")
            row[metric+"_mean"] = float(np.mean(values))
            row[metric+"_median"] = float(np.median(values))
            row[metric+"_std"] = float(np.std(values, ddof=1)) if len(values)>1 and np.isfinite(values).all() else float("nan")
        rows.append(row)
    return rows

"""Float32 checkpoint inference and native-grid segmentation metrics."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from torch.nn import functional as F
import yaml
from src.data.io import read_pair
from src.data.preprocessing import preprocess
from src.models.unet import create_model
from src.evaluation.metrics import binary_metrics, summarize, TARGETS, PRIMARY_TARGETS

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_TARGETS = ("lv_cavity", "lv_epicardial_region", "left_atrium")


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_value(value):
    if isinstance(value, dict): return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [json_value(v) for v in value]
    if isinstance(value, np.generic): return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(json_value(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_prediction(prediction, reference_path, output_path):
    reference = sitk.ReadImage(str(reference_path))
    if reference.GetDimension() == 2:
        array = prediction
    elif reference.GetDimension() == 3 and reference.GetSize()[2] == 1:
        array = prediction[None]
    else:
        raise ValueError("Expected a single annotated native endpoint")
    result = sitk.GetImageFromArray(array.astype(np.uint8))
    result.CopyInformation(reference)
    sitk.WriteImage(result, str(output_path), True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_aug_frozen.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Directory containing the patient folders")
    parser.add_argument("--split", choices=["validation", "testing"], default="validation")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-patients", type=int, help="Partial evaluation only")
    args = parser.parse_args()
    if args.limit_patients is not None and args.limit_patients < 1: parser.error("Patient limit must be positive")
    config = yaml.safe_load(resolve(args.config).read_text(encoding="utf-8"))
    checkpoint_path = resolve(args.checkpoint)
    checkpoint_hash = sha(checkpoint_path)
    # Published inference assets contain only tensors and primitive metadata.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("release_format") != 1:
        raise ValueError("Use the portable release checkpoint, not an optimizer/RNG training checkpoint")
    for section in ("seed", "model", "training", "loss", "selection", "evaluation"):
        if checkpoint["config"][section] != config[section]: raise ValueError("Checkpoint/config mismatch: " + section)
    if checkpoint["config"]["data"]["size"] != config["data"]["size"]: raise ValueError("Preprocessing size mismatch")
    manifest_path = resolve(config["data"]["manifest"])
    if sha(manifest_path) != checkpoint["manifest_sha256"]: raise ValueError("Frozen patient manifest changed")
    manifest = pd.read_csv(manifest_path)
    if manifest.groupby("patient").split.nunique().max() != 1: raise ValueError("Patient leakage in manifest")
    rows = manifest[manifest.split == args.split].copy()
    if rows.empty or rows[["patient", "view", "phase"]].duplicated().any() or not (rows.groupby("patient").size() == 4).all():
        raise ValueError("Expected four distinct annotated endpoints per patient")
    if args.limit_patients:
        rows = rows[rows.patient.isin(sorted(rows.patient.unique())[:args.limit_patients])].copy()
    rows = rows.reset_index(drop=True)
    output = resolve(args.output_dir)
    if output.exists() and any(output.iterdir()): raise FileExistsError("Existing outputs protected; choose another directory")
    image_root = args.data_root.resolve() if args.data_root else resolve(config["data"]["root"])
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    model = create_model(config["model"]).to(device).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    if not all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()): raise FloatingPointError("Nonfinite checkpoint weights")
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictions").mkdir()
    state = {"status": "running", "split": args.split, "partial_evaluation": args.limit_patients is not None,
             "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": checkpoint["epoch"],
             "manifest_sha256": sha(manifest_path), "precision": "float32", "postprocessing": "none",
             "restoration": "bilinear class probabilities, align_corners=False, native argmax",
             "nonfinite_policy": "inf retained in CSV; JSON null with explicit surface-failure counts"}
    write_json(output / "state.json", state)
    metrics, cases, small_dice = [], [], []
    try:
        with torch.inference_mode():
            for start in range(0, len(rows), int(config["training"]["batch_size"])):
                group = rows.iloc[start:start+int(config["training"]["batch_size"])].to_dict("records")
                native = [read_pair(image_root / r["image"], image_root / r["mask"]) for r in group]
                prepared = [preprocess(x, y, config["data"]["size"]) for x, y, _ in native]
                logits = model(torch.from_numpy(np.stack([x for x, _ in prepared])).to(device))
                if not torch.isfinite(logits).all(): raise FloatingPointError("Nonfinite logits")
                probabilities, small = logits.float().softmax(1), logits.argmax(1).cpu().numpy()
                for i, (row, (image, truth, physical)) in enumerate(zip(group, native)):
                    direction = np.asarray(physical["direction"])
                    dim = int(round(np.sqrt(direction.size)))
                    direction = direction.reshape(dim, dim)
                    if not np.allclose(direction.T @ direction, np.eye(dim), atol=1e-5): raise ValueError("Non-orthonormal physical axes")
                    spacing = (physical["spacing_y_mm"], physical["spacing_x_mm"])
                    if not np.allclose(spacing, [row["spacing_y_mm"], row["spacing_x_mm"]], atol=1e-6, rtol=0): raise ValueError("Native spacing changed")
                    prediction = F.interpolate(probabilities[i:i+1], size=image.shape, mode="bilinear", align_corners=False).argmax(1)[0].cpu().numpy().astype(np.uint8)
                    case_id = f'{row["patient"]}_{row["view"]}_{row["phase"]}'
                    filename = "predictions/" + case_id + "_pred.nii.gz"
                    save_prediction(prediction, image_root / row["image"], output / filename)
                    scores, small_scores = {}, []
                    for structure, labels in TARGETS.items():
                        result = binary_metrics(np.isin(prediction, labels), np.isin(truth, labels), spacing)
                        scores[structure] = result["dice"]
                        metrics.append({"case_id": case_id, **{k: row[k] for k in ("patient", "view", "phase", "quality")},
                                        "structure": structure, "spacing_y_mm": spacing[0], "spacing_x_mm": spacing[1], **result})
                        if structure in PRIMARY_TARGETS:
                            p, t = np.isin(small[i], labels), np.isin(prepared[i][1], labels)
                            den = int(p.sum() + t.sum())
                            small_scores.append(2 * int((p & t).sum()) / den if den else 1.)
                    small_dice.append(small_scores)
                    cases.append({**row, "case_id": case_id, "mean_foreground_dice": float(np.mean([scores[s] for s in PRIMARY_TARGETS])),
                                  "requested_region_macro_dice": float(np.mean([scores[s] for s in OFFICIAL_TARGETS])), "prediction": filename})
                print(f"Evaluated {min(start+len(group), len(rows))}/{len(rows)} {args.split} images", flush=True)
        frame, case_frame = pd.DataFrame(metrics), pd.DataFrame(cases)
        frame.to_csv(output / "metrics.csv", index=False); case_frame.to_csv(output / "cases.csv", index=False)
        pd.DataFrame(summarize(frame, ["structure"])).to_csv(output / "metrics_by_structure.csv", index=False)
        groups = []
        for columns in (["phase"], ["view"], ["view", "phase"], ["quality"]):
            groups.extend({"group_type": "+".join(columns), **r} for r in summarize(frame, ["structure", *columns]))
        pd.DataFrame(groups).to_csv(output / "metrics_by_group.csv", index=False)
        pd.DataFrame(summarize(frame, ["patient", "structure"])).to_csv(output / "metrics_by_patient.csv", index=False)
        if args.split == "validation" and not args.limit_patients:
            if abs(float(np.mean(small_dice)) - checkpoint["best_dice"]) > 1e-4: raise ValueError("Resized validation selection score changed")
        if sha(checkpoint_path) != checkpoint_hash: raise ValueError("Checkpoint changed during evaluation")
        state.update(status="complete", finished_at_utc=datetime.now(timezone.utc).isoformat(),
                     images=len(cases), patients=int(case_frame.patient.nunique()),
                     native_mean_foreground_dice=float(case_frame.mean_foreground_dice.mean()),
                     native_requested_region_macro_dice=float(case_frame.requested_region_macro_dice.mean()),
                     surface_failure_rows=int((frame.surface_status == "one_empty").sum()), checkpoint_unchanged=True)
        write_json(output / "state.json", state)
        print("Completed " + json.dumps(json_value(state)), flush=True)
    except BaseException as error:
        state.update(status="failed", error=str(error)); write_json(output / "state.json", state)
        raise


if __name__ == "__main__": main()

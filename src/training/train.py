"""Reproducible training, smoke checks, monitoring and resumable checkpoints."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import random
import subprocess
import sys
import time
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

ROOT=Path(__file__).resolve().parents[2]
from src.data.dataset import CamusDataset
from src.models.unet import create_model
from src.losses.dice_ce import create_loss, loss_with_components
from src.training.validate import validate
from src.training.stability import initialize_model, clip_gradients, ZeroGradientGuard


def resolve(path):
    path=Path(path)
    return path if path.is_absolute() else ROOT/path


def atomic_json(path,data):
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path,data):
    temporary=path.with_suffix(".tmp")
    torch.save(data,temporary)
    temporary.replace(path)


def gpu_snapshot():
    try:
        text=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                                      "--format=csv,noheader,nounits"],text=True,timeout=5).strip()
        return text.splitlines()[0]
    except (OSError,subprocess.SubprocessError):
        return "unavailable"


def curves(history,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    frame=pd.DataFrame(history)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot(frame.epoch,frame.train_loss,label="Training")
    axes[0].plot(frame.epoch,frame.val_loss,label="Validation")
    if "train_regional_loss" in frame:
        axes[0].plot(frame.epoch,frame.val_regional_loss,"--",label="Validation Dice + weighted CE")
    axes[0].set(xlabel="Epoch",ylabel="Dice + Cross-Entropy loss" if "train_regional_loss" in frame else "Multiclass soft Dice loss")
    axes[0].legend()
    axes[1].plot(frame.epoch,frame.val_dice,label="Mean foreground")
    for name in ["cavity","myocardium","atrium"]:
        axes[1].plot(frame.epoch,frame["val_dice_"+name],label=name)
    axes[1].set(xlabel="Epoch",ylabel="Per-image validation Dice",ylim=(0,1))
    axes[1].legend()
    fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/baseline_aug_frozen.yaml"))
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--data-root",type=Path,help="Folder containing patient0001, patient0002, etc.")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--no-amp",action="store_true",
                        help="Use float32 on the GPU; also supported when resuming an AMP checkpoint")
    parser.add_argument("--stop-after-epoch",type=int,
                        help="Stop at an intermediate epoch without changing the frozen configuration; resume later")
    args=parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in {".",".."}:
        parser.error("run-id must be a simple directory name")
    config=yaml.safe_load(resolve(args.config).read_text())
    if args.smoke:
        config["training"].update(epochs=2,min_epochs=2,early_stopping_patience=2,
                                  batch_size=2,accumulation_steps=1,tensorboard=False)
    training=config["training"]
    if args.stop_after_epoch is not None and args.stop_after_epoch < 1:
        parser.error("stop-after-epoch must be positive")
    end_epoch=min(int(training["epochs"]),args.stop_after_epoch or int(training["epochs"]))
    if training["num_workers"]!=0:
        raise ValueError("This Windows RAM-cache baseline uses num_workers=0")
    run=ROOT/"experiments"/args.run_id
    checkpoints=ROOT/"checkpoints"/args.run_id
    if not args.resume and (run.exists() or checkpoints.exists()):
        raise FileExistsError("Existing experiment protected; choose a new run-id or explicitly resume")
    if args.resume and not run.is_dir():
        raise FileNotFoundError("Resume requires the original run directory")
    run.mkdir(parents=True,exist_ok=True); checkpoints.mkdir(parents=True,exist_ok=True)
    log_file=run/"train.log"
    def log(message):
        print(message,flush=True)
        with log_file.open("a",encoding="utf-8") as handle: handle.write(message+"\n")
    seed=int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(min(4,os.cpu_count() or 1)); cv2.setNumThreads(1)
    device=torch.device(args.device)
    if device.type=="cuda":
        if not torch.cuda.is_available(): raise RuntimeError("Requested CUDA is unavailable; full training was not started")
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=bool(training["deterministic"])
    torch.use_deterministic_algorithms(bool(training["deterministic"]))
    amp=bool(training["amp"]) and device.type=="cuda" and not args.no_amp
    generator=torch.Generator().manual_seed(seed)
    data=config["data"]
    criterion=create_loss(config["loss"])
    if args.data_root is not None: data["root"]=str(args.data_root.resolve())
    common=dict(data_root=resolve(data["root"]),manifest=resolve(data["manifest"]),size=data["size"],
                cache=data["cache"],seed=seed,limit_patients=2 if args.smoke else None)
    started=time.monotonic()
    state={"status":"loading_data","run_id":args.run_id,"mode":"smoke" if args.smoke else "full",
           "started_at_utc":datetime.now(timezone.utc).isoformat()}
    atomic_json(run/"state.json",state)
    log(f"Run {args.run_id}: loading only training/validation manual endpoint pairs")
    train_data=CamusDataset(split="training",augmentation=data["augmentation"],**common)
    val_data=CamusDataset(split="validation",augmentation=False,**common)
    if set(train_data.rows.patient)&set(val_data.rows.patient): raise ValueError("Patient leakage")
    train_loader=DataLoader(train_data,batch_size=training["batch_size"],shuffle=True,
                            generator=generator,num_workers=0,pin_memory=device.type=="cuda",drop_last=False)
    val_loader=DataLoader(val_data,batch_size=training["batch_size"],shuffle=False,
                          num_workers=0,pin_memory=device.type=="cuda")
    model=create_model(config["model"]).to(device)
    if not args.resume:
        initialize_model(model,training.get("initialization","pytorch_default"),
                         float(training.get("output_init_gain",1.0)))
    if training["optimizer"]!="adam": raise ValueError("Reviewed baseline uses Adam")
    optimizer=torch.optim.Adam(model.parameters(),lr=training["learning_rate"],weight_decay=training["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",init_scale=1024.,enabled=amp)
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    metadata={"run_id":args.run_id,"mode":state["mode"],"config_hash":config_hash,
              "python":sys.version,"torch":torch.__version__,"cuda_runtime":torch.version.cuda,
              "device":str(device),"gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
              "parameters":sum(p.numel() for p in model.parameters()),
              "training_images":len(train_data),"validation_images":len(val_data),
              "training_patients":sorted(train_data.rows.patient.unique().tolist()),
              "validation_patients":sorted(val_data.rows.patient.unique().tolist()),
              "effective_batch_size":training["batch_size"]*training["accumulation_steps"],
              "source_files_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted((ROOT/"src").rglob("*.py"))},
              "checkpoint_selection":"Highest validation per-image disjoint foreground Dice; testing not loaded"}
    if not args.resume:
        (run/"resolved_config.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
        atomic_json(run/"run_metadata.json",metadata)
    best=-float("inf"); best_epoch=0; start_epoch=1; bad_epochs=0; history=[]
    if args.resume:
        # Resume only an explicitly selected trusted checkpoint from this local experiment.
        checkpoint=torch.load(resolve(args.resume),map_location="cpu",weights_only=False)
        if checkpoint["config_hash"]!=config_hash: raise ValueError("Resume configuration mismatch")
        for name,value in checkpoint["model"].items():
            if torch.is_floating_point(value) and not torch.isfinite(value).all():
                raise FloatingPointError(f"Checkpoint contains nonfinite model tensor: {name}")
        # Preserve an earlier float32 recovery on subsequent resumes.
        if checkpoint.get("runtime_amp") is False and amp:
            amp=False
            scaler=torch.amp.GradScaler("cuda",enabled=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if amp: scaler.load_state_dict(checkpoint["scaler"])
        generator.set_state(checkpoint["loader_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type=="cuda": torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        random.setstate(checkpoint["python_rng"]); np.random.set_state(checkpoint["numpy_rng"])
        train_data.rng.bit_generator.state=checkpoint["augmentation_rng"]
        best=checkpoint["best_dice"]; best_epoch=checkpoint["best_epoch"]
        start_epoch=checkpoint["epoch"]+1; bad_epochs=checkpoint["bad_epochs"]
        history=[row for row in json.loads((run/"history.json").read_text())
                 if row["epoch"]<=checkpoint["epoch"]]
        if start_epoch>int(training["epochs"]):
            raise ValueError("Checkpoint already reached the configured epoch budget")
    if end_epoch < start_epoch:
        raise ValueError("Requested stop epoch precedes the next checkpoint epoch")
    precision_path=run/"precision_events.json"
    precision_events=json.loads(precision_path.read_text()) if precision_path.exists() else []
    precision_events.append({"recorded_at_utc":datetime.now(timezone.utc).isoformat(),
                             "start_epoch":start_epoch,"runtime_amp":amp,
                             "precision":"float16_autocast" if amp else "float32",
                             "no_amp_requested":args.no_amp,
                             "resume_checkpoint":str(args.resume) if args.resume else None})
    atomic_json(precision_path,precision_events)
    writer=None
    gradient_guard=ZeroGradientGuard(training.get("zero_gradient_patience",3))
    try:
        if training["tensorboard"]:
            from torch.utils.tensorboard import SummaryWriter
            writer=SummaryWriter(str(run/"tensorboard"))
        state.update(status="training",parameters=metadata["parameters"],training_images=len(train_data),
                     validation_images=len(val_data),epoch=start_epoch-1,
                     best_dice=best if best_epoch else None,device=str(device),runtime_amp=amp)
        atomic_json(run/"state.json",state)
        log(json.dumps({"parameters":metadata["parameters"],"images":[len(train_data),len(val_data)],
                        "microbatch":training["batch_size"],"effective_batch":metadata["effective_batch_size"],"amp":amp}))
        first_check=None
        for epoch in range(start_epoch,end_epoch+1):
            if hasattr(criterion,"set_epoch"): criterion.set_epoch(epoch)
            if device.type=="cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
            epoch_start=time.monotonic()
            model.train(); optimizer.zero_grad(set_to_none=True)
            train_loss=0.; seen=0; first_grad_norm=None
            grad_norms=[]
            train_max_abs_logit=0.
            component_sums={}
            accumulation=int(training["accumulation_steps"])
            for step,batch in enumerate(train_loader):
                image=batch["image"].to(device,non_blocking=True)
                target=batch["mask"].to(device,non_blocking=True)
                group_start=(step//accumulation)*accumulation
                group_batches=min(accumulation,len(train_loader)-group_start)
                with torch.autocast(device_type=device.type,enabled=amp):
                    logits=model(image)
                    loss,components=loss_with_components(criterion,logits,target)
                if logits.shape!=(image.shape[0],4,*image.shape[-2:]): raise ValueError("Invalid output dimensions")
                if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                    indices=batch["index"].tolist()
                    cases=train_data.rows.iloc[indices][["patient","view","phase"]].to_dict("records")
                    raise FloatingPointError(f"Nonfinite forward output/loss at epoch={epoch}, "
                                             f"batch={step+1}, amp={amp}, cases={cases}")
                if first_check is None:
                    first_check={"input_shape":list(image.shape),"target_shape":list(target.shape),
                                 "output_shape":list(logits.shape),"target_labels":torch.unique(target).cpu().tolist(),
                                 "initial_loss":float(loss.detach()),"forward_finite":bool(torch.isfinite(logits).all())}
                train_max_abs_logit=max(train_max_abs_logit,float(logits.detach().abs().max()))
                scaler.scale(loss/group_batches).backward()
                if (step+1)%accumulation==0 or step+1==len(train_loader):
                    scaler.unscale_(optimizer)
                    norm=clip_gradients(model.parameters(),training.get("max_grad_norm"))
                    norm_value=float(norm)
                    gradient_guard.observe(norm_value,components.get("regional",float(loss.detach())))
                    grad_norms.append(norm_value)
                    if first_grad_norm is None: first_grad_norm=float(norm)
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                train_loss+=float(loss.detach())*image.shape[0]; seen+=image.shape[0]
                for key,value in components.items():
                    component_sums[key]=component_sums.get(key,0.)+value*image.shape[0]
            result=validate(model,val_loader,criterion,device,amp=amp)
            if device.type=="cuda": torch.cuda.synchronize()
            elapsed=time.monotonic()-epoch_start
            improved=result["dice"]>best
            if improved: best=result["dice"]; best_epoch=epoch; bad_epochs=0
            else: bad_epochs+=1
            record={"epoch":epoch,"train_loss":train_loss/seen,"val_loss":result["loss"],"val_dice":result["dice"],
                    **dict(zip(["val_dice_cavity","val_dice_myocardium","val_dice_atrium"],result["dice_per_class"])),
                    "epoch_seconds":elapsed,"gpu_peak_allocated_MiB":torch.cuda.max_memory_allocated(device)/1024**2 if device.type=="cuda" else 0.,
                    "gpu_util_memory_temperature_power":gpu_snapshot() if device.type=="cuda" else "cpu",
                    "learning_rate":optimizer.param_groups[0]["lr"],
                    "gradient_norm_mean":sum(grad_norms)/len(grad_norms),
                    "gradient_norm_max":max(grad_norms),
                    "train_max_abs_logit":train_max_abs_logit,
                    "val_max_abs_logit":result["max_abs_logit"],
                    "val_prediction_pixel_counts":result["prediction_pixel_counts"],
                    "val_truth_pixel_counts":result["truth_pixel_counts"],
                    "val_foreground_fraction":result["prediction_foreground_fraction"],
                    "val_mean_max_probability":result["mean_max_probability"],
                    "gradient_norm_first_update":first_grad_norm,"optimizer_steps":(len(train_loader)+accumulation-1)//accumulation}
            if components:
                record.update({f"train_{key}_loss":value/seen for key,value in component_sums.items()})
                record.update({f"val_{key}_loss":value for key,value in result["loss_components"].items()})
                record["ce_weight"]=criterion.ce_weight
            history.append(record)
            atomic_json(run/"history.json",history)
            import pandas as pd
            pd.DataFrame(history).to_csv(run/"history.csv",index=False)
            checkpoint={"epoch":epoch,"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),"runtime_amp":amp,
                        "config":config,"config_hash":config_hash,"best_dice":best,"best_epoch":best_epoch,"bad_epochs":bad_epochs,
                        "loader_rng":generator.get_state(),"torch_rng":torch.get_rng_state(),
                        "cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else [],
                        "python_rng":random.getstate(),"numpy_rng":np.random.get_state(),
                        "augmentation_rng":train_data.rng.bit_generator.state}
            save_checkpoint(checkpoints/"last.pt",checkpoint)
            if improved:
                save_checkpoint(checkpoints/"best.pt",checkpoint)
                save_checkpoint(checkpoints/"best_weights.pt",{
                    "release_format":1,"model":model.state_dict(),"config":config,
                    "epoch":epoch,"best_dice":best,
                    "manifest_sha256":hashlib.sha256(resolve(data["manifest"]).read_bytes()).hexdigest(),
                    "source_checkpoint_sha256":hashlib.sha256((checkpoints/"best.pt").read_bytes()).hexdigest()})
            state.update(epoch=epoch,best_dice=best,best_epoch=best_epoch,
                         elapsed_seconds=time.monotonic()-started,last_epoch=record)
            atomic_json(run/"state.json",state)
            log(json.dumps(record))
            if writer:
                for name in ["train_loss","val_loss","val_dice","val_dice_cavity","val_dice_myocardium","val_dice_atrium"] + [key for key in record if key.endswith("_loss") and key not in {"train_loss","val_loss"}]:
                    writer.add_scalar(name,record[name],epoch)
                writer.flush()
            if epoch>=int(training["min_epochs"]) and bad_epochs>=int(training["early_stopping_patience"]):
                state["stop_reason"]="Validation Dice patience reached"
                break
        curves(history,run/"training_curves.png")
        first_check.update(backward_pass="passed",gradient_norm_first_update=history[0]["gradient_norm_first_update"],
                           smoke_epochs_completed=len(history) if args.smoke else None)
        first_check["first_checked_epoch"]=start_epoch
        first_check["gradient_norm_first_update"]=next(row["gradient_norm_first_update"]
                                                       for row in history if row["epoch"]==start_epoch)
        atomic_json(run/"numerical_checks.json",first_check)
        staged_stop=end_epoch<int(training["epochs"]) and "stop_reason" not in state
        state.update(status="staged_stop" if staged_stop else "complete",finished_at_utc=datetime.now(timezone.utc).isoformat(),
                     stop_reason=state.get("stop_reason","Configured epoch budget completed"),
                     checkpoint=str((checkpoints/"best.pt").relative_to(ROOT)))
        if staged_stop:
            state["stop_reason"]="Requested intermediate checkpoint; full training is not complete"
            state["resume_checkpoint"]=str((checkpoints/"last.pt").relative_to(ROOT))
        atomic_json(run/"state.json",state)
        log(("Stopped at staged checkpoint " if staged_stop else "Completed ")+json.dumps(state))
    except BaseException as exc:
        state.update(status="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",
                     error=f"{type(exc).__name__}: {exc}",finished_at_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(run/"state.json",state)
        raise
    finally:
        if writer: writer.close()


if __name__=="__main__": main()

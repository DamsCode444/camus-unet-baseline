"""Validation on resized masks; checkpoint selection uses per-image foreground Dice."""
import torch
from src.losses.dice_ce import loss_with_components


@torch.inference_mode()
def validate(model,loader,criterion,device,amp=False):
    model.eval()
    total_loss = 0.
    dice_sum = torch.zeros(3,device=device,dtype=torch.float64)
    prediction_counts = torch.zeros(4,device=device,dtype=torch.int64)
    truth_counts = torch.zeros(4,device=device,dtype=torch.int64)
    max_abs_logit = 0.
    confidence_sum = 0.
    pixel_count = 0
    count = 0
    component_sums = {}
    for batch in loader:
        image = batch["image"].to(device,non_blocking=True)
        truth = batch["mask"].to(device,non_blocking=True)
        with torch.autocast(device_type=device.type,enabled=amp):
            logits = model(image)
            loss,components = loss_with_components(criterion,logits,truth)
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite validation logits or loss")
        max_abs_logit = max(max_abs_logit,float(logits.detach().abs().max()))
        confidence_sum += float(logits.float().softmax(1).amax(1).sum())
        pixel_count += truth.numel()
        prediction = logits.argmax(1)
        prediction_counts[0] += (prediction == 0).sum()
        truth_counts[0] += (truth == 0).sum()
        for i,label in enumerate([1,2,3]):
            p,t = prediction == label, truth == label
            prediction_counts[label] += p.sum()
            truth_counts[label] += t.sum()
            intersection = (p&t).sum((1,2)).double()
            denominator = p.sum((1,2))+t.sum((1,2))
            score = torch.where(denominator>0,2*intersection/denominator.clamp_min(1),1.)
            dice_sum[i] += score.sum()
        total_loss += float(loss)*image.shape[0]
        for key,value in components.items():
            component_sums[key] = component_sums.get(key,0.) + value*image.shape[0]
        count += image.shape[0]
    per_class = (dice_sum/count).cpu().tolist()
    return {"loss":total_loss/count,"dice":sum(per_class)/3,"dice_per_class":per_class,"images":count,
            "prediction_pixel_counts":prediction_counts.cpu().tolist(),
            "truth_pixel_counts":truth_counts.cpu().tolist(),
            "prediction_foreground_fraction":float(prediction_counts[1:].sum())/pixel_count,
            "max_abs_logit":max_abs_logit,"mean_max_probability":confidence_sum/pixel_count,
            "loss_components":{key:value/count for key,value in component_sums.items()}}

# CAMUS Baseline U-Net

A standalone release of the frozen **seed-42 augmented U-Net 1**, trained with multiclass soft Dice + Cross-Entropy. The selected checkpoint is epoch **107** (training stopped at 137); the model has **1,976,644 parameters**. It uses four labels: background 0, LV cavity 1, myocardium 2, and left atrium 3.

## Measured results

Native-grid metrics for this checkpoint, on the fixed local split (400 training / 50 validation / 50 test patients; 200 annotated endpoints in each evaluation split):

| Mean Dice | Validation | Test |
|---|---:|---:|
| Historical macro: cavity, myocardium, atrium | 0.907632 | 0.901875 |
| Requested-region macro: cavity, epicardial union, atrium | 0.935402 | 0.930897 |

| Structure | Validation Dice | Test Dice |
|---|---:|---:|
| LV endocardium (1) | 0.935021 | 0.930251 |
| LV epicardial region (1+2) | 0.956040 | 0.951873 |
| Left atrium (3) | 0.915144 | 0.910566 |
| Myocardium (2) | 0.872730 | 0.864808 |

These are the released model's **single-seed** results, not a two-seed average. Validation selected the checkpoint. The test cohort has already been evaluated in the completed frozen study. The local split/mirror protocol does not establish an official CAMUS leaderboard rank. Full structure-wise Dice, IoU, HD95, ASSD and sample SDs are recorded in `release_metadata.json`.

## Install (Windows PowerShell)

```powershell
conda create -n camus-baseline python=3.11 pip -y
conda activate camus-baseline
Set-Location -LiteralPath 'D:\camus-baseline-unet'
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

For a CPU environment, replace `cu126` with `cpu` in the PyTorch command. CPU inference is supported; the measured experiment used Python 3.11.15 and PyTorch 2.8.0+cu126 on an RTX 3050 Ti Laptop GPU. [Official PyTorch installation archive](https://pytorch.org/get-started/previous-versions/).

## Data and checkpoint

Obtain CAMUS separately. `--data-root` must point to the directory containing `patient0001`, `patient0002`, etc., with endpoint `.nii` files. No image data are included. Keep `splits/camus_endpoints.csv` unchanged to preserve the measured patient partition; alternatively place the data under the config's `data/CAMUS/database_nifti` path.

**Checkpoint delivery is planned through [GitHub Releases](https://github.com/DamsCode444/camus-unet-baseline/releases); publication is pending.** The portable inference asset is named `baseline_aug_seed42.pt`. After it is published, download it into `checkpoints/`. It contains the selected weights and primitive metadata, without optimizer/RNG objects, and loads with `weights_only=True`.

Expected SHA256:

```text
8401f056aa7c50026699ef0a829f3dd11204d5dde2abf2e03cdac3d05e8e816d
```

Check a downloaded asset with:

```powershell
Get-FileHash -LiteralPath .\checkpoints\baseline_aug_seed42.pt -Algorithm SHA256
```

## Evaluate on native grids

```powershell
$CamusRoot = 'D:\datasets\CAMUS\database_nifti'
python scripts/evaluate.py --config configs/baseline_aug_frozen.yaml --checkpoint checkpoints/baseline_aug_seed42.pt --data-root $CamusRoot --split validation --device cuda --output-dir results/validation
```

The explicit `--split testing` option selects the local test partition. Use it only under a predefined evaluation plan; this project's test cohort is already used. `--limit-patients 2` performs a partial check; it is not the full result reported above. Existing output folders are protected.

Inference is float32. Class probabilities are restored bilinearly (`align_corners=False`) to the original image grid before argmax. No postprocessing is applied. Native NIfTI labels retain physical geometry. Outputs include raw per-image metrics, case scores, structure/group/patient CSVs and `state.json`.

HD95 is the maximum directed 95th percentile; ASSD weights all bidirectional four-connected boundary points in native mm. These are not substituted for challenge Hausdorff/MAD. Empty-mask failures remain explicit: both empty gives overlap 1 and distance 0; exactly one empty gives overlap 0 and distance infinity. CSV retains infinity; JSON uses null with surface-failure counts.

## Train the frozen recipe

```powershell
python scripts/train.py --config configs/baseline_aug_frozen.yaml --data-root $CamusRoot --run-id baseline_aug_seed42 --device cuda
```

Recipe: 256x256 per-image min-max preprocessing; paired rotation ?10? and translation ?3% (no flips/scale/intensity jitter); Adam 1e-4; microbatch 8 with accumulation 4; gradient clipping 1.0; float32; at most 200 epochs, minimum 50 and patience 30. Dice includes background and CE is unweighted with weight 1. Hidden convolutions use Kaiming initialization; the output uses Xavier gain 0.1. Checkpoint selection uses resized per-image mean Dice over labels 1/2/3.

A bounded setup check is available through `--smoke` (two patients per split, two epochs). Training writes logs, configuration, history, TensorBoard events and checkpoints. `best_weights.pt` is the portable inference output; `best.pt`/`last.pt` also contain optimizer/RNG state for resuming your own trusted training run:

```powershell
python scripts/train.py --config configs/baseline_aug_frozen.yaml --data-root $CamusRoot --run-id baseline_aug_seed42 --device cuda --resume checkpoints/baseline_aug_seed42/last.pt
```

No full retraining was performed during packaging. Numerical extraction checks cover equivalent loss/gradients, initialization, augmentation, bounded training/resume, and saved validation predictions; this does not promise identical retraining across hardware/software versions.

## Citation and provenance

Leclerc et al., IEEE TMI 2019, [doi:10.1109/TMI.2019.2900516](https://doi.org/10.1109/TMI.2019.2900516). See `NOTICE.md` for implementation/mirror provenance and license status. The checkpoint, image data, experiments and generated results are excluded from Git.

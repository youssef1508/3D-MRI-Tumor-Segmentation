# 3D Brain Tumour Segmentation on BraTS 2021: which MRI sequences actually matter?

A volumetric 3D U-Net (PyTorch + MONAI) that segments glioma sub-regions from multi-parametric MRI, plus a controlled **modality ablation** asking how much each MRI sequence contributes, and whether the answer changes when labelled data is scarce.

Everything runs on a single free Kaggle T4 GPU. The point of the project is the constrained-compute setting: 100 training patients, about 15 minutes per model.

![Validation predictions](figures/validation_grid.png)

## Results at a glance

**Modality ablation.** The architecture, split, seed, augmentation, loss and schedule are identical across runs; only the input channels change. Training used 100 patients for 100 epochs, and validation used 10 held-out patients.

| Input sequences | Necrotic core | Edema | Enhancing tumour | Mean Dice | % of all-4 |
|---|---|---|---|---|---|
| FLAIR + T1ce + T1 + T2 | 0.400 | 0.663 | 0.669 | **0.578** | 100 |
| FLAIR + T1ce + T2 | 0.373 | 0.608 | 0.629 | 0.537 | 92.9 |
| **FLAIR + T1ce** | 0.360 | 0.604 | 0.618 | **0.527** | **91.2** |
| T1ce only | 0.368 | 0.375 | 0.547 | 0.430 | 74.4 |
| T2 only | 0.223 | 0.485 | 0.284 | 0.331 | 57.3 |
| FLAIR only | 0.085 | 0.575 | 0.266 | 0.309 | 53.5 |
| T1 only | 0.136 | 0.335 | 0.280 | 0.251 | 43.4 |

Main findings:

- **FLAIR + T1ce alone keeps about 91% of the full four-sequence performance.** Adding T2 back only brings it to about 93%.
- **Each sequence carries the sub-region it should.**
  - FLAIR alone does well on edema: 0.575, within 0.09 of the all-4 model.
  - FLAIR alone almost completely misses the necrotic core (0.085).
  - T1ce alone is the best single sequence for enhancing tumour (0.547 vs 0.266 for FLAIR), as expected since enhancement is defined by contrast uptake.
- **Pre-contrast T1 is the weakest single input**, which also matches what you'd expect clinically.

![Modality ablation](figures/modality_ablation.png)

**Modality × training-set size.** Mean Dice:

| Input sequences | n = 25 | n = 50 | n = 100 |
|---|---|---|---|
| All-4 | 0.439 | 0.472 | 0.578 |
| FLAIR + T1ce | 0.402 | 0.421 | 0.527 |
| T1ce only | 0.389 | 0.410 | 0.430 |
| FLAIR only | 0.246 | 0.218 | 0.309 |

The gap to all-4 *narrows* as training data shrinks. For FLAIR + T1ce the gap is 0.051 at n = 100 and 0.037 at n = 25. For T1ce only it is 0.148 at n = 100 and 0.050 at n = 25. With few labels, the model seems limited by examples more than by input information. This is a single-seed result on 10 validation patients, so treat it as a hypothesis, not a finding (see Limitations).

![Grid](figures/modality_x_trainsize_grid.png)

## What's in the notebook

`notebooks/3d_brats_segmentation.ipynb` runs top to bottom on Kaggle:

1. **Data preparation.** Extract BraTS 2021 and reorient every volume to RAS. Resize to 64 × 128 × 128 and z-score normalise each channel over non-zero voxels. Remap labels {0, 1, 2, 4} → {0, 1, 2, 3}. The first 110 patients are preloaded into RAM (about 2.3 GB), so training has no disk I/O.
2. **Model.** MONAI `UNet`, 3D, five levels (16 → 256 channels), two residual units per level. It uses `DiceCELoss` (background excluded), Adam with lr 1e-3, and cosine annealing.
3. **Sanity check.** The model overfits a single patient (loss 0.019 after 200 steps) to prove the pipeline can learn.
4. **Full training.** 200 epochs on 100 patients.
5. **Evaluation.** Per-patient comparison grid, contour overlays, a 3D marching-cubes rendering of predicted vs ground-truth tumour, maximum-intensity projections, and per-patient Dice.
6. **Modality ablation.** Seven input subsets, with results checkpointed to JSON after each run so a Kaggle timeout loses nothing.
7. **Modality × training-size grid.** Four subsets × n ∈ {25, 50}, reusing the n = 100 runs.
### Follow-up experiments: `notebooks/followup_experiments.ipynb`

This notebook is self-contained, so on Kaggle you just click **Run All**. It retrains the all-4 model, plus FLAIR + T1ce and FLAIR + T1ce + T2, with the same recipe and seed as above. It then evaluates them on **50 further held-out patients** with:

- BraTS-region Dice (WT / TC / ET), HD95 and surface Dice, with empty-region cases handled correctly
- tumour volume error in mL
- Dice when a sequence is missing at test time, compared with models trained without it
- Dice under simulated patient motion
- model confidence vs accuracy
- STL mesh export of predicted and true tumours

*Results will be added here once the notebook has been run.*

| 3D rendering | Maximum-intensity projections |
|---|---|
| ![3D](figures/tumor_3d_render.png) | ![MIP](figures/mip_projections.png) |

## How to run

1. Create a Kaggle notebook with a **T4 GPU** and **internet on**.
2. Add the dataset [BraTS 2021 Task 1](https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1).
3. Upload `notebooks/3d_brats_segmentation.ipynb` and check `TAR_PATH` in the config cell.
4. Run all. The main model takes roughly an hour. The ablation takes about 2 hours (7 × 15–17 min) and the grid about 50 minutes.

To run locally, use `pip install -r requirements.txt` and point `TAR_PATH` / `DATA_DIR` at your copy of the data.

## Limitations

- **Small, fixed validation set.** Validation uses 10 patients, and they are the next 10 IDs in sorted order, not a random or stratified split. Differences of a few Dice points between subsets are within noise.
- **Single seed.** Every number above comes from one training run. Repeating with 3 seeds and reporting mean ± std is the obvious next step.
- **Per-label Dice, not the BraTS regions.** The tables above score the raw labels (necrotic core, edema, enhancing). The official BraTS metrics use nested regions: whole tumour, tumour core and enhancing tumour. The follow-up notebook adds the region metrics. Even so, results at this resolution aren't comparable to challenge leaderboards.
- **Downsampled resolution.** Volumes are resized from 240 × 240 × 155 to 64 × 128 × 128 to fit the T4, and Dice is computed on that grid, not at native resolution.
- **Empty-class handling.** In sections 5 and 7, when a class is absent from both prediction and ground truth, the Dice function returns 0 rather than excluding the case. This can pull down the necrotic-core average. The follow-up notebook fixes this.
- **No external baseline yet.** nnU-Net has not been trained on the same split, so there's no claim that this model is competitive. The contribution is the controlled comparison between input subsets, not the absolute numbers.

Modality dropout on BraTS is well studied (HeMIS, Havaei et al. 2016; U-HVED, Dorent et al. 2019; ACN, Wang et al. 2021). This project doesn't propose a new method. It characterises the trade-off in a low-compute, low-data regime that matches what smaller research groups can actually run.

## Next steps

- [ ] 3 seeds per configuration with error bars
- [x] BraTS region metrics (WT / TC / ET), HD95 and surface Dice (follow-up notebook)
- [ ] nnU-Net baseline on the same split
- [ ] Random or cross-validated split with a larger validation set
- [ ] Evaluate on the official BraTS validation data

## Data and citation

BraTS 2021 data: U. Baid et al., *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification*, arXiv:2107.02314 (2021); B. H. Menze et al., IEEE TMI 34(10), 2015; S. Bakas et al., Scientific Data 4, 2017. The data is not redistributed here. Download it from the source under its own terms.

## Author

**Youssef Karim**, MBBCh student, Faculty of Medicine, Alexandria University.

Code is released under the MIT License (see `LICENSE`).

# Avchon audio models: training report

Trained 5 December 2026 on public data. These are research models, **not** a
medical device; they must not be used to diagnose anyone.

## Data

| Dataset | What was used | Source |
|---|---|---|
| ICBHI 2017 Respiratory Sound Database | All 920 stethoscope recordings, 126 patients | Hugging Face mirror `CoughMamba/icbhi` (original WAVs + file names) |
| COUGHVID v3 (EPFL, CC BY 4.0) | 2,338 recordings with a clear expert majority vote on cough type (1,798 dry, 540 wet) | Official `public_dataset_v3.zip`, MD5 `7c6cdf18…ba718` (matches Zenodo 10.5281/zenodo.7024894) |

`prepare_datasets.py --download` reproduces both downloads and the features.

### Label mapping (lung-sound model)

| Class | ICBHI diagnoses | Recordings | Patients |
|---|---|---|---|
| `healthy_lungs` | Healthy | 35 | 26 |
| `chronic_respiratory_disease` | COPD (793), Bronchiectasis (16), Asthma (1) | 810 | 72 |
| `acute_respiratory_infection` | Pneumonia (37), URTI (23), Bronchiolitis (13), LRTI (2) | 75 | 28 |

The original classes `asthma`, `hantavirus` and `bacterial_respiratory_disease`
were dropped: ICBHI has a single asthma recording and no public dataset has
the other two. `cough_dry` / `cough_wet` moved to a separate cough model,
because cough type describes a cough rather than a condition.

## Method

- Audio → 10 s windows (50 % overlap) → 64-band log-mel spectrogram (22.05 kHz,
  up to 8 kHz), scaled to [0, 1]. Recording score = mean of its window scores.
- **Evaluation:** 5-fold stratified cross-validation. For ICBHI the folds are
  grouped **by patient**: no patient is ever in both train and test. Without
  this, scores are inflated, because the model learns each patient's voice,
  stethoscope and chest position. The metric is balanced accuracy (mean recall
  per class), because the classes are very imbalanced. Chance is 0.33 for 3
  classes and 0.50 for 2.
- Two model types were compared:
  - **Linear:** logistic regression (C = 0.05, class-balanced) on each mel
    band's mean and standard deviation (128 features).
  - **CNN:** 5 conv layers + global average pooling, with SpecAugment,
    patient-balanced weights, label smoothing and a cosine LR schedule.

## Results (out-of-fold, unseen patients / recordings)

### Lung-sound model: deployed = linear

| Model | Balanced acc. (patient) | Balanced acc. (recording) | Recall healthy / chronic / acute (patient) |
|---|---|---|---|
| **Linear** | **0.67** (0.67, 0.70, 0.67 over 3 CV shuffles) | **0.67** | 0.65 / 0.79 / 0.57 |
| CNN | 0.56 | 0.58 | 0.81 / 0.71 / 0.18 |

Patient-level confusion matrix (linear; rows = truth, columns = predicted
healthy / chronic / acute):

```
healthy  [17,  1,  8]
chronic  [ 2, 57, 13]
acute    [ 8,  4, 16]
```

The CNN run was affected by a BatchNorm momentum problem that was fixed
afterwards. Its ~1 h cross-validation was not re-run for the lung model. Rerun:
`python train_audio_model.py --task lung --arch cnn`.

### Cough model: deployed = linear

| Model | Balanced acc. | Recall dry / wet |
|---|---|---|
| **Linear** | **0.60** (0.60, 0.60, 0.59 over 3 shuffles) | 0.61 / 0.59 |
| CNN (after the BatchNorm fix) | 0.59 | 0.63 / 0.55 |

Dry vs wet is only modestly predictable from crowdsourced phone audio. The
COUGHVID experts themselves often disagree on cough type, which caps what any
model can learn from these labels.

## Limitations

- **Small patient numbers.** The healthy and acute classes come from only 26
  and 28 patients. Expect roughly ±0.05 swings in these numbers from a
  different split.
- **Recording-device confound.** In ICBHI, stethoscope type and recording site
  partly correlate with diagnosis (many healthy and acute recordings are
  paediatric). Some of what the model learned may be the device, not the lungs.
- **Domain shift.** ICBHI was recorded with clinical stethoscopes. Recordings
  from a phone microphone will look different and should not be expected to
  reach these scores.
- **No synchronized multimodal data.** The video and sensor models are still
  untrained (synthetic or mock). The ensemble now skips them automatically
  until real weights exist.

## Files

- `lung_sound_model.npz`, `cough_model.npz`: model parameters. Inference is
  pure NumPy for the linear models. CNN weights load on TF 2.14+.
- `lung_metrics.json`, `cough_metrics.json`: full cross-validation output.

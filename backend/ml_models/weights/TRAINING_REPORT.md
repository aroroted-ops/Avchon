# Avchon audio models: training report

Trained 5 December 2026 on public data. These are research models, **not** a
medical device; they must not be used to diagnose anyone.

## Round 2: pretrained embeddings, more data, crackle/wheeze detector

### What changed

| Item | Done |
|---|---|
| Pretrained audio model | PANNs Cnn14 16 kHz (AudioSet, Zenodo 10.5281/zenodo.3987831, CC BY 4.0) used as a frozen feature extractor, with linear heads on top. OPERA was not used because its weights are CC BY-NC (non-commercial). |
| More lung data | **SPRSound** (SJTU, CC BY 4.0): 2,838 recordings, up to 4 per patient, from 710 usable paediatric patients with diagnoses. **KAUH** (Fraiwan et al. 2021, CC BY 4.0): 56 adult patients in our classes, 3 stethoscope filters per recording. **HF_Lung V1** was downloaded but not used: it has no diagnoses, and CPU time ran out. |
| Crackle / wheeze detector | Built from 10,907 SPRSound breathing-event annotations (Fine/Coarse Crackle, Wheeze, Rhonchi, Stridor). ICBHI's own per-cycle annotations were not available: the official site is unreachable and the mirrors omit them. |
| Cough segmentation | Energy-envelope hysteresis keeps only the cough bursts (`ml_models/cough_segmentation.py`). |
| Soft labels | Each cough is weighted by the fraction of experts who called it wet, so 2-of-3 wet counts as 0.67. |
| Metadata | Age, gender, respiratory condition and fever/muscle pain were tested as extra inputs. |
| Cross-dataset tests | Leave-one-dataset-out over ICBHI / SPRSound / KAUH. |

Patients per class used for the lung model:

| | healthy | chronic | acute |
|---|---|---|---|
| ICBHI | 26 | 72 | 28 |
| SPRSound | 72 | 75 (asthma, bronchiectasis) | 563 (pneumonia, bronchitis, URTI, bronchiolitis) |
| KAUH | 35 | 16 (asthma, COPD) | 5 (pneumonia) |

### Cough model: deployed = PANNs on segmented coughs, soft labels

Balanced accuracy on clips where the experts' majority is clear (5-fold CV, mean of 3 shuffles):

| Model | Balanced acc. | AUC |
|---|---|---|
| Round 1: log-mel linear | 0.60 | — |
| PANNs, full clip | 0.61 | 0.66 |
| PANNs, segmented coughs | 0.63 | 0.68 |
| **PANNs, segmented, soft labels (deployed)** | **0.64** | **0.69** |
| + segment statistics | 0.63 | 0.68 |
| + questionnaire metadata | 0.63 | 0.68 |

Segmentation and soft labels each helped a little. Metadata and segment
statistics changed nothing beyond seed noise (±0.01), so they are not used.

### Lung model: the important result is cross-dataset

| Patient-level balanced accuracy (3 classes, chance 0.33) | PANNs | log-mel |
|---|---|---|
| Within ICBHI (5-fold) | 0.63 | 0.67 |
| Within SPRSound | 0.48 | 0.48 |
| Within KAUH | 0.53 | 0.38 |
| Pooled, all three datasets (deployed model) | 0.60 | — |
| **Trained on 2 datasets, tested on ICBHI** | **0.41** | 0.30 |
| **… tested on SPRSound** | **0.37** | 0.33 |
| **… tested on KAUH** | **0.33** | 0.29 |

| Patient AUC, healthy vs any disease | PANNs | log-mel |
|---|---|---|
| Within ICBHI / SPRSound / KAUH | 0.91 / 0.65 / 0.92 | 0.87 / 0.59 / 0.66 |
| Leave-one-dataset-out: ICBHI / SPRSound / KAUH | 0.76 / 0.53 / 0.61 | 0.55 / 0.44 / 0.51 |

What this means:

- **Diagnosis does not transfer between hospitals or devices.** A model
  trained on two datasets is near chance on the third. Round 1's 0.67 within
  ICBHI was largely learned from ICBHI's own recording conditions. A model
  that scores well within one dataset will not score that well on Avchon's
  users.
- **Pretrained features generalise better than log-mel in every test**,
  most clearly for healthy vs disease (0.76 vs 0.55 AUC on unseen ICBHI), but
  not yet well enough to rely on.
- **The pooled model's 0.60 is partly a dataset shortcut.** Inside SPRSound
  it recognises 95 % of acute children but only 11 % of healthy and none of
  the chronic ones, mostly answering "acute" (79 % of SPRSound patients are acute).
- Adding the detector's crackle/wheeze summary to the diagnosis head did not
  help (0.600 vs 0.605).
- Asthma as a 4th class reached 0.66 balanced accuracy pooled, but asthma
  recall was only 0.48 and the result is confounded by dataset, so it was not
  adopted.

**Deployed lung model:** PANNs + linear head trained on all three datasets
(C = 0.001), because it is the most robust across datasets. The response
also includes the crackle/wheeze detector's output, marked experimental.

### Crackle / wheeze detector

| | Crackle AUC | Wheeze AUC |
|---|---|---|
| SPRSound events, patient-grouped CV | 0.78 | 0.86 |
| KAUH recordings (external, file-name labels) | 0.49 | 0.64 |

It works on the device it was trained on and degrades sharply on another.
Its probabilities on adult ICBHI recordings often saturate at 0 or 1.

### Files (round 2)

- `lung_sound_model_panns.npz`: diagnosis head + crackle/wheeze heads.
- `cough_model_panns.npz`: dry/wet head.
- `pretrained_metrics.json`: every number above.
- PANNs weights: `ml_models/weights/panns/Cnn14_16k_mAP=0.438.pth` (358 MB,
  git-ignored; `python prepare_datasets.py --download-panns`). Without them,
  or without PyTorch, the backend falls back to the round-1 log-mel models.

---

# Round 1 (log-mel, ICBHI + COUGHVID only)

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

"""
Download public respiratory audio datasets and turn them into training features.

Datasets
--------
ICBHI 2017 Respiratory Sound Database (920 stethoscope recordings, 126 patients)
    Source: Hugging Face mirror `CoughMamba/icbhi` (original WAVs with original
    file names, so we keep the patient ID for patient-level splits).
    Diagnoses are grouped into the lung-sound classes in config.LUNG_SOUND_CLASSES.

COUGHVID v3 (EPFL, CC BY 4.0)
    Source: official `public_dataset_v3.zip` (Zenodo 10.5281/zenodo.7024894),
    fetched from the Hugging Face mirror `dronefreak/COUGHVID` (same MD5).
    Only the ~2.9k recordings labelled by expert physicians are used; the
    experts' `cough_type` votes give the dry / wet label.

Usage
-----
    python prepare_datasets.py --download          # fetch + build features
    python prepare_datasets.py                     # build features from data/datasets
Output: data/processed/lung_sound_features.npz, data/processed/cough_features.npz
"""

import argparse
import hashlib
import io
import json
import logging
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATASET_DIR, PROCESSED_DIR, LUNG_SOUND_CLASSES, COUGH_CLASSES
from ml_models.audio_features import (
    features_from_waveform, load_audio, resample,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("prepare_datasets")

ICBHI_REPO = "CoughMamba/icbhi"
ICBHI_FILES = [f"data/train-0000{i}-of-00005.parquet" for i in range(5)]
COUGHVID_REPO = "dronefreak/COUGHVID"
COUGHVID_ZIP = "original/public_dataset_v3.zip"
COUGHVID_MD5 = "7c6cdf184748a2600538c331ba0ba718"   # published on Zenodo

# ICBHI diagnosis -> lung-sound class (chronic vs acute grouping used in the literature)
ICBHI_TO_CLASS = {
    "Healthy": "healthy_lungs",
    "COPD": "chronic_respiratory_disease",
    "Bronchiectasis": "chronic_respiratory_disease",
    "Asthma": "chronic_respiratory_disease",
    "Pneumonia": "acute_respiratory_infection",
    "URTI": "acute_respiratory_infection",
    "LRTI": "acute_respiratory_infection",
    "Bronchiolitis": "acute_respiratory_infection",
}
ICBHI_LABEL_NAMES = ["Asthma", "Bronchiectasis", "Bronchiolitis", "COPD",
                     "Healthy", "LRTI", "Pneumonia", "URTI"]
# cap windows per recording so the 64 COPD patients with many long
# recordings don't swamp everything else
MAX_WINDOWS_PER_RECORDING = 6


# ── download ────────────────────────────────────────────────────────────────

def download(dest: Path):
    from huggingface_hub import hf_hub_download

    icbhi_dir = dest / "icbhi"
    for f in ICBHI_FILES:
        log.info("Downloading ICBHI %s", f)
        hf_hub_download(ICBHI_REPO, f, repo_type="dataset", local_dir=icbhi_dir)

    cv_dir = dest / "coughvid"
    log.info("Downloading COUGHVID v3 (2.3 GB)")
    path = hf_hub_download(COUGHVID_REPO, COUGHVID_ZIP, repo_type="dataset", local_dir=cv_dir)
    md5 = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            md5.update(chunk)
    if md5.hexdigest() != COUGHVID_MD5:
        raise RuntimeError("COUGHVID zip checksum does not match the official release")
    log.info("COUGHVID checksum OK")


# ── ICBHI ───────────────────────────────────────────────────────────────────

def build_icbhi(src: Path):
    import pyarrow.parquet as pq
    import soundfile as sf

    files = sorted(src.glob("**/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No ICBHI parquet files under {src}")
    class_to_id = {v: k for k, v in LUNG_SOUND_CLASSES.items()}

    X, y, groups, rec_ids, diagnoses = [], [], [], [], []
    rec_index = 0
    for f in files:
        table = pq.ParquetFile(f)
        for batch in table.iter_batches(batch_size=16):
            for row in batch.to_pylist():
                name = Path(row["audio"]["path"]).name
                patient = int(re.match(r"(\d+)_", name).group(1))
                diag = ICBHI_LABEL_NAMES[row["label"]]
                wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
                wav = resample(wav.mean(axis=1), sr)
                feats = features_from_waveform(wav, max_windows=MAX_WINDOWS_PER_RECORDING)
                X.append(feats)
                y += [class_to_id[ICBHI_TO_CLASS[diag]]] * len(feats)
                groups += [patient] * len(feats)
                rec_ids += [rec_index] * len(feats)
                diagnoses += [diag] * len(feats)
                rec_index += 1
        log.info("ICBHI: %s done (%d recordings so far)", f.name, rec_index)

    X = np.concatenate(X).astype(np.float16)
    out = PROCESSED_DIR / "lung_sound_features.npz"
    np.savez_compressed(out, X=X, y=np.array(y), groups=np.array(groups),
                        recording=np.array(rec_ids), diagnosis=np.array(diagnoses))
    log.info("Saved %s: %d windows from %d recordings, %d patients",
             out, len(X), rec_index, len(set(groups)))
    log.info("Recordings per diagnosis: %s",
             dict(Counter(dict(zip(rec_ids, diagnoses)).values())))


# ── COUGHVID ────────────────────────────────────────────────────────────────

def coughvid_labels(meta: pd.DataFrame) -> pd.DataFrame:
    """Majority vote of the experts' cough_type, ignoring 'unknown' and no-cough clips."""
    rows = []
    for _, r in meta.iterrows():
        votes = []
        for i in range(1, 5):
            t, q = r.get(f"cough_type_{i}"), r.get(f"quality_{i}")
            if isinstance(t, str) and t in ("dry", "wet") and q != "no_cough":
                votes.append(t)
        if not votes:
            continue
        c = Counter(votes).most_common()
        if len(c) > 1 and c[0][1] == c[1][1]:
            continue  # experts split evenly
        rows.append({"uuid": r["uuid"], "cough_type": c[0][0], "n_votes": len(votes)})
    return pd.DataFrame(rows)


def build_coughvid(src: Path):
    zips = sorted(src.glob("**/public_dataset_v3.zip"))
    dirs = sorted(p.parent for p in src.glob("**/metadata_compiled.csv"))
    if dirs:
        root = dirs[0]
    elif zips:
        root = src / "extracted"
        log.info("Extracting %s", zips[0])
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(root)
        root = next(root.glob("**/metadata_compiled.csv")).parent
    else:
        raise FileNotFoundError(f"No COUGHVID data under {src}")

    meta = pd.read_csv(root / "metadata_compiled.csv")
    labels = coughvid_labels(meta)
    log.info("COUGHVID expert-labelled usable recordings: %s",
             labels.cough_type.value_counts().to_dict())
    class_to_id = {v: k for k, v in COUGH_CLASSES.items()}

    X, y, groups = [], [], []
    for i, r in enumerate(labels.itertuples()):
        audio = next((p for ext in (".webm", ".ogg", ".wav")
                      if (p := root / f"{r.uuid}{ext}").exists()), None)
        if audio is None:
            continue
        try:
            wav = load_audio(audio)
        except Exception as e:  # a handful of files are corrupt
            log.warning("skip %s: %s", audio.name, e)
            continue
        if len(wav) < 2205:  # < 0.1 s
            continue
        feats = features_from_waveform(wav, max_windows=1)
        X.append(feats)
        y += [class_to_id[f"cough_{r.cough_type}"]] * len(feats)
        groups += [i] * len(feats)
        if i % 250 == 0:
            log.info("COUGHVID: %d / %d", i, len(labels))

    X = np.concatenate(X).astype(np.float16)
    out = PROCESSED_DIR / "cough_features.npz"
    np.savez_compressed(out, X=X, y=np.array(y), groups=np.array(groups))
    log.info("Saved %s: %d clips %s", out, len(X), Counter(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch datasets first")
    ap.add_argument("--data-dir", type=Path, default=DATASET_DIR)
    ap.add_argument("--only", choices=["icbhi", "coughvid"])
    a = ap.parse_args()
    if a.download:
        download(a.data_dir)
    if a.only in (None, "icbhi"):
        build_icbhi(a.data_dir / "icbhi")
    if a.only in (None, "coughvid"):
        build_coughvid(a.data_dir / "coughvid")


if __name__ == "__main__":
    main()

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

SPRSound (SJTU paediatric, CC BY 4.0)  - git clone of
    github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound: ~6.5k recordings, per-patient
    diagnoses and crackle / wheeze event annotations.
KAUH lung sounds (Fraiwan et al. 2021, Mendeley 10.17632/jwyy9np4gv.3, CC BY 4.0) -
    112 adult patients, 3 stethoscope filters per recording.
PANNs Cnn14 16 kHz (Zenodo 10.5281/zenodo.3987831, CC BY 4.0) - pretrained
    audio network used as a frozen feature extractor.

Usage
-----
    python prepare_datasets.py --download          # ICBHI + COUGHVID, log-mel features
    python prepare_datasets.py --download-extra    # + SPRSound, KAUH, PANNs weights (~5 GB)
    python prepare_datasets.py --panns             # PANNs features for all four datasets (~1-2 h CPU)
    python train_pretrained_models.py              # train + evaluate the PANNs-based models
Output: data/processed/{lung_sound,cough}_features.npz and data/processed/panns/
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


KAUH_FILES = {  # Mendeley public API file ids, sha256 from the dataset page
    "audio.zip": ("99d7bd63-eb5d-4000-9c2a-a8dd31168cbc",
                  "8093b608584c631b016086e1f2df38f89db5eae0234a42fe9ab5cdaac7121d7c"),
}
SPRSOUND_GIT = "https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound"
PANNS_FILE = "Cnn14_16k_mAP=0.438.pth"
PANNS_MD5 = "362fc5ff18f1d6ad2f6d464b45893f2c"          # Zenodo 10.5281/zenodo.3987831
PANNS_URLS = [f"https://zenodo.org/records/3987831/files/{PANNS_FILE}?download=1",
              # byte-identical mirror (same MD5), used if Zenodo rate-limits
              f"https://huggingface.co/niobures/PANNs/resolve/main/models/pretrained/{PANNS_FILE}"]


def download_panns():
    from config import PANNS_DIR
    w = PANNS_DIR / PANNS_FILE
    if w.exists() and hashlib.md5(w.read_bytes()).hexdigest() == PANNS_MD5:
        log.info("PANNs weights already present"); return
    for url in PANNS_URLS:
        try:
            log.info("Downloading PANNs Cnn14 weights (358 MB) from %s", url.split("/")[2])
            _fetch(url, w)
            if hashlib.md5(w.read_bytes()).hexdigest() == PANNS_MD5:
                log.info("PANNs checksum OK"); return
            log.warning("PANNs checksum mismatch from %s", url)
        except Exception as e:
            log.warning("PANNs download from %s failed: %s", url, e)
    w.unlink(missing_ok=True)
    raise RuntimeError("Could not download verified PANNs weights")


def _fetch(url, dest: Path):
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as r, open(dest, "wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)


def download_extra(dest: Path):
    import subprocess
    spr = dest / "sprsound"
    if not spr.exists():
        log.info("Cloning SPRSound (~4.4 GB)")
        subprocess.run(["git", "clone", "--depth", "1", SPRSOUND_GIT, str(spr)], check=True)
    kauh = dest / "kauh"
    for name, (fid, sha) in KAUH_FILES.items():
        target = kauh / name
        if not target.exists():
            log.info("Downloading KAUH %s", name)
            _fetch(f"https://data.mendeley.com/public-files/datasets/jwyy9np4gv/files/{fid}/file_downloaded", target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != sha:
            raise RuntimeError("KAUH checksum mismatch")
        with zipfile.ZipFile(target) as z:
            z.extractall(kauh / "audio")
    download_panns()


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
    ap.add_argument("--download-extra", action="store_true", help="fetch SPRSound, KAUH and PANNs weights")
    ap.add_argument("--panns", action="store_true", help="extract PANNs features for all datasets and exit")
    ap.add_argument("--download-panns", action="store_true",
                    help="only fetch the PANNs weights needed to run the pretrained models")
    a = ap.parse_args()
    if a.download:
        download(a.data_dir)
    if a.download_panns:
        download_panns()
        if not (a.download or a.download_extra or a.panns):
            return
    if a.download_extra:
        download_extra(a.data_dir)
    if a.panns:
        from config import PANNS_DIR
        from data_pipeline.panns_features import extract_all
        extract_all(a.data_dir, PROCESSED_DIR / "panns", PANNS_DIR)
        return
    if a.only in (None, "icbhi"):
        build_icbhi(a.data_dir / "icbhi")
    if a.only in (None, "coughvid"):
        build_coughvid(a.data_dir / "coughvid")


if __name__ == "__main__":
    main()

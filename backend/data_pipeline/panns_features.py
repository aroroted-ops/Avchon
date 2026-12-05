"""
PANNs feature extraction for all audio datasets (run via prepare_datasets.py --panns).

Per lung recording (ICBHI, SPRSound, KAUH):
  - one pooled Cnn14 embedding per 10 s window
  - the frame-level features of each window (one vector per ~0.32 s), stored
    as float16 in <source>_frames.f16, used by the crackle/wheeze detector
  - for SPRSound: one pooled vector per annotated breathing event
Per COUGHVID expert-labelled clip: embedding of the full clip and of the
cough-segmented clip, segment statistics, expert votes and questionnaire data.
"""

import glob
import io
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ml_models.audio_features import resample, load_audio
from ml_models.cough_segmentation import segment_coughs
from ml_models.pretrained_heads import SR, WIN, window_starts_16k

log = logging.getLogger("panns_features")
MAX_WINDOWS = 6
MAX_SPR_RECORDINGS_PER_PATIENT = 4   # keeps every SPRSound patient, halves CPU time
ICBHI_NAMES = ["Asthma", "Bronchiectasis", "Bronchiolitis", "COPD", "Healthy", "LRTI", "Pneumonia", "URTI"]
SPR_SUMMARIES = ["SPRSound_patient_summary.csv", "Grand_Challenge'23_patient_summary.csv",
                 "Grand_Challenge'24_patient_summary.csv"]


def lung_records(source, root: Path):
    import soundfile as sf

    if source == "icbhi":
        import pyarrow.parquet as pq
        for f in sorted(root.glob("**/*.parquet")):
            for b in pq.ParquetFile(f).iter_batches(batch_size=8):
                for r in b.to_pylist():
                    n = os.path.basename(r["audio"]["path"])[:-4]
                    y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
                    yield dict(name=n, patient="icbhi_" + n.split("_")[0], diag=ICBHI_NAMES[r["label"]],
                               sound=None, device=n.split("_")[-1], events=None), y.mean(1), sr
    elif source == "kauh":
        for f in sorted(root.glob("**/*.wav")):
            parts = f.stem.split(",")
            pid, diag = parts[0].split("_", 1)
            y, sr = sf.read(f, dtype="float32", always_2d=True)
            yield dict(name=f.stem, patient="kauh_" + pid[2:], diag=diag.strip(), sound=parts[1].strip(),
                       device="Litt3200_" + pid[0], events=None), y.mean(1), sr
    elif source == "sprsound":
        summ = pd.concat([pd.read_csv(root / "Patient Summary" / f, dtype={"patient_num": str})
                          for f in SPR_SUMMARIES])
        summ["patient_num"] = summ.patient_num.str.zfill(8)
        diag = summ.drop_duplicates("patient_num", keep="last").set_index("patient_num").disease.to_dict()
        wavs, jsons = {}, {}
        for f in root.glob("**/*.wav"):
            wavs.setdefault(f.stem, f)
        for f in root.glob("**/*.json"):
            try:
                j = json.loads(f.read_text())
            except Exception:
                continue
            if f.stem not in jsons or ("record_annotation" in j and "record_annotation" not in jsons[f.stem]):
                jsons[f.stem] = j
        per_patient = {}
        for n in sorted(wavs):
            j = jsons.get(n, {})
            if j.get("record_annotation") == "Poor Quality":
                continue
            pnum = n.split("_")[0].zfill(8)
            if per_patient.get(pnum, 0) >= MAX_SPR_RECORDINGS_PER_PATIENT:
                continue
            per_patient[pnum] = per_patient.get(pnum, 0) + 1
            y, sr = sf.read(wavs[n], dtype="float32", always_2d=True)
            yield dict(name=n, patient="spr_" + pnum, diag=diag.get(pnum), sound=j.get("record_annotation"),
                       device="Yunting", events=j.get("event_annotation", [])), y.mean(1), sr


def extract_lung(source, root: Path, out: Path, ext):
    out.mkdir(parents=True, exist_ok=True)
    fs = ext.frame_seconds
    meta, embs, wrec, frame_index, ev_rows, ev_emb = [], [], [], [], [], []
    off, t0 = 0, time.time()
    with open(out / f"{source}_frames.f16", "wb") as ff:
        for i, (m, y, sr) in enumerate(lung_records(source, root)):
            y16 = resample(y, sr, SR)
            rec_frames = []
            for k, s0 in enumerate(window_starts_16k(len(y16), MAX_WINDOWS)):
                pooled, fr = ext.embed_with_frames(y16[s0:s0 + WIN])
                embs.append(pooled.astype(np.float16)); wrec.append(i)
                ff.write(fr.astype(np.float16).tobytes())
                start = s0 / SR
                frame_index.append((i, start, off, len(fr))); off += len(fr)
                rec_frames.append((start, fr))
            for e in (m.pop("events") or []):
                st, en = float(e["start"]) / 1000, float(e["end"]) / 1000
                vecs = []
                for s, fr in rec_frames:
                    centers = s + (np.arange(len(fr)) + 0.5) * fs
                    sel = (centers >= st) & (centers <= en)
                    c = (st + en) / 2
                    if not sel.any() and s <= c <= s + len(fr) * fs:
                        sel[min(int((c - s) / fs), len(fr) - 1)] = True
                    if sel.any():
                        vecs.append(fr[sel])
                if vecs:
                    v = np.concatenate(vecs)
                    ev_emb.append((v.max(0) + v.mean(0)).astype(np.float16))
                    ev_rows.append(dict(rec=i, patient=m["patient"], type=e["type"], dur=en - st))
            m.update(rec=i, n_windows=len(rec_frames), seconds=len(y16) / SR)
            meta.append(m)
            if i % 200 == 0:
                log.info("%s: %d recordings, %.0fs", source, i, time.time() - t0)
    pd.DataFrame(meta).to_csv(out / f"{source}_recordings.csv", index=False)
    np.savez(out / f"{source}_windows.npz", emb=np.stack(embs), rec=np.array(wrec),
             frame_index=np.array(frame_index, dtype=np.float64))
    if ev_rows:
        pd.DataFrame(ev_rows).to_csv(out / f"{source}_events.csv", index=False)
        np.save(out / f"{source}_event_emb.npy", np.stack(ev_emb))
    log.info("%s done: %d recordings, %d windows, %d events", source, len(meta), len(embs), len(ev_rows))


def extract_cough(root: Path, out: Path, ext):
    meta_csv = next(root.glob("**/metadata_compiled.csv"))
    clips = meta_csv.parent
    meta = pd.read_csv(meta_csv)
    rows = []
    for _, r in meta.iterrows():
        dry = wet = 0
        for i in range(1, 5):
            t, q = r.get(f"cough_type_{i}"), r.get(f"quality_{i}")
            if isinstance(t, str) and t in ("dry", "wet") and q != "no_cough":
                dry += t == "dry"; wet += t == "wet"
        if dry + wet:
            rows.append(dict(uuid=r.uuid, dry_votes=dry, wet_votes=wet, p_wet=wet / (dry + wet), age=r.age,
                             gender=r.gender, respiratory_condition=r.respiratory_condition,
                             fever_muscle_pain=r.fever_muscle_pain))
    labels = pd.DataFrame(rows)
    keep, e_full, e_seg, stats = [], [], [], []
    for k, r in enumerate(labels.itertuples()):
        path = next((clips / f"{r.uuid}{e}" for e in (".webm", ".ogg", ".wav") if (clips / f"{r.uuid}{e}").exists()), None)
        if path is None:
            continue
        try:
            y = load_audio(path, sr=SR)[:10 * SR]
        except Exception as e:
            log.warning("skip %s: %s", r.uuid, e); continue
        if len(y) < SR // 10:
            continue
        seg, segs = segment_coughs(y, SR)
        e_full.append(ext.embed([y])[0].astype(np.float16))
        e_seg.append(ext.embed([seg[:10 * SR]])[0].astype(np.float16))
        durs = [b - a for a, b in segs]
        stats.append([len(segs), float(np.mean(durs)) if durs else 0.0, float(sum(durs)), len(y) / SR])
        keep.append(k)
        if k % 250 == 0:
            log.info("coughvid: %d / %d", k, len(labels))
    labels.iloc[keep].reset_index(drop=True).to_csv(out / "cough_meta.csv", index=False)
    np.savez(out / "cough_feats.npz", emb_full=np.stack(e_full), emb_seg=np.stack(e_seg),
             segstats=np.array(stats, np.float32))
    log.info("coughvid done: %d clips", len(keep))


def extract_all(dataset_dir: Path, out: Path, panns_dir: Path, sources=("icbhi", "sprsound", "kauh", "coughvid")):
    from ml_models.panns import PannsFeatureExtractor
    ext = PannsFeatureExtractor("cnn14_16k", panns_dir)
    for s in sources:
        if s == "coughvid":
            extract_cough(dataset_dir / "coughvid", out, ext)
        else:
            extract_lung(s, dataset_dir / s, out, ext)

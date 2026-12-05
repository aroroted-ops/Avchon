"""
Train and evaluate the PANNs-based respiratory models.

    python prepare_datasets.py --download --download-extra --panns
    python train_pretrained_models.py

Lung model (ICBHI 2017 + SPRSound + KAUH -> healthy / chronic / acute)
  1. crackle / wheeze detectors on SPRSound breathing-event annotations
     (patient-grouped CV AUC; external check on KAUH's recording labels)
  2. diagnosis head on PANNs window embeddings, with and without the
     detector's summary features (cross-fitted, so no event of a test patient
     is ever used to build that patient's features)
  3. patient-grouped 5-fold CV on the pooled data, per-dataset breakdown
  4. leave-one-dataset-out: train on two datasets, test on the third
Cough model (COUGHVID expert subset -> dry / wet)
  full clip vs cough-segmented, hard vs soft (vote-fraction) labels,
  with / without segment statistics and questionnaire metadata.

The best configuration of each (by cross-validated balanced accuracy) is
refit on all data and saved to ml_models/weights/*_panns.npz, with all
results in ml_models/weights/pretrained_metrics.json.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from config import (PROCESSED_DIR, MODELS_DIR, LUNG_SOUND_CLASSES,
                    LUNG_SOUND_PANNS_MODEL_PATH, COUGH_PANNS_MODEL_PATH)
from ml_models.pretrained_heads import (LinearHead, save_heads, SLIDE, STEP, DET_SCALE)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train_pretrained")

SOURCES = ("icbhi", "sprsound", "kauh")
CLASS_MAP = {
    "icbhi": {"Healthy": 0, "COPD": 1, "Bronchiectasis": 1, "Asthma": 1,
              "Pneumonia": 2, "URTI": 2, "LRTI": 2, "Bronchiolitis": 2},
    "sprsound": {"Control Group": 0, "Control group": 0, "Asthma": 1, "Bronchiectasia": 1,
                 "Protracted bacterial bronchitis": 1, "Pneumonia (non-severe)": 2,
                 "Pneumonia (severe)": 2, "Bronchitis": 2, "Acute upper respiratory infection": 2,
                 "Bronchiolitis": 2},
    # KAUH heart failure / fibrosis / effusion / ambiguous "BRON" are outside our classes
    "kauh": {"N": 0, "asthma": 1, "copd": 1, "pneumonia": 2},
}
ASTHMA = {"icbhi": {"Asthma"}, "sprsound": {"Asthma"}, "kauh": {"asthma"}}
CRACKLE_TYPES = ["Fine Crackle", "Coarse Crackle", "Wheeze+Crackle"]
WHEEZE_TYPES = ["Wheeze", "Rhonchi", "Stridor", "Wheeze+Crackle"]


# ── helpers ─────────────────────────────────────────────────────────────────

def fit_head(X, y, C, sample_weight=None, balanced=True):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced" if balanced else None)
    clf.fit(sc.transform(X), y, sample_weight=sample_weight)
    return LinearHead.from_sklearn(sc, clf)


def summary(y, p, groups):
    P = pd.DataFrame(p).groupby(np.asarray(groups)).mean()
    yt = pd.Series(np.asarray(y)).groupby(np.asarray(groups)).first().loc[P.index].values
    yp = P.values.argmax(1)
    labels = list(range(p.shape[1]))
    return {"n": int(len(yt)),
            "balanced_accuracy": round(float(balanced_accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", labels=labels, zero_division=0)), 4),
            "recall": [round(float(x), 3) for x in recall_score(yt, yp, average=None, labels=labels, zero_division=0)],
            "confusion": confusion_matrix(yt, yp, labels=labels).tolist()}


# ── lung ────────────────────────────────────────────────────────────────────

class LungData:
    def __init__(self, feat_dir: Path):
        recs, embs, wrecs, self.frames = [], [], [], []
        off = 0
        for s in SOURCES:
            r = pd.read_csv(feat_dir / f"{s}_recordings.csv", dtype={"patient": str})
            w = np.load(feat_dir / f"{s}_windows.npz")
            r["source"], r["y"] = s, r.diag.map(CLASS_MAP[s])
            r["asthma"] = r.diag.isin(ASTHMA[s])
            r["rec_g"] = r.rec + off
            recs.append(r); embs.append(w["emb"]); wrecs.append(w["rec"] + off)
            self.frames.append((feat_dir / f"{s}_frames.f16", w["frame_index"], off))
            off += len(r)
        self.R = pd.concat(recs, ignore_index=True)
        self.emb = np.concatenate(embs).astype(np.float32)
        self.wrec = np.concatenate(wrecs)
        ev = pd.read_csv(feat_dir / "sprsound_events.csv", dtype={"patient": str})
        E = np.load(feat_dir / "sprsound_event_emb.npy").astype(np.float32)
        ev["crackle"] = ev.type.isin(CRACKLE_TYPES).astype(int)
        ev["wheeze"] = ev.type.isin(WHEEZE_TYPES).astype(int)
        normal = np.where(ev.crackle + ev.wheeze == 0)[0]
        rng = np.random.RandomState(0)
        sel = np.sort(np.r_[np.where(ev.crackle + ev.wheeze > 0)[0],
                            rng.choice(normal, min(len(normal), 8000), replace=False)])
        self.ev, self.E = ev.iloc[sel].reset_index(drop=True), E[sel]
        self.V, self.vrec = self._sliding()

    def _sliding(self):
        vecs, recs = [], []
        for path, fi, off in self.frames:
            mm = np.memmap(path, dtype=np.float16, mode="r").reshape(-1, 2048)
            for rec, _, o, n in fi:
                fr = np.asarray(mm[int(o):int(o) + int(n)], dtype=np.float32)
                for a in range(0, max(1, len(fr) - SLIDE + 1), STEP):
                    g = fr[a:a + SLIDE]
                    vecs.append((g.max(0) + g.mean(0)).astype(np.float16))
                    recs.append(int(rec) + off)
        return np.stack(vecs), np.array(recs)

    def detectors(self, exclude_patients=()):
        m = ~self.ev.patient.isin(set(exclude_patients)).values
        return (fit_head(self.E[m], self.ev.crackle.values[m], 0.01),
                fit_head(self.E[m], self.ev.wheeze.values[m], 0.01))

    def det_features(self, dets, recs):
        recs = np.asarray(recs)
        sel = np.isin(self.vrec, recs)
        V = self.V[sel].astype(np.float32)
        pc = dets[0].predict_proba(V)[:, 1]
        pw = dets[1].predict_proba(V)[:, 1]
        g = pd.DataFrame({"rec": self.vrec[sel], "c": pc, "w": pw}).groupby("rec")
        agg = pd.DataFrame({"cmax": g.c.max(), "cmean": g.c.mean(), "cfrac": g.c.apply(lambda x: (x > .5).mean()),
                            "wmax": g.w.max(), "wmean": g.w.mean(), "wfrac": g.w.apply(lambda x: (x > .5).mean())})
        return agg.reindex(recs).fillna(0).values.astype(np.float32)


def lung_experiments(D: LungData):
    res = {}
    ev, E = D.ev, D.E
    # 1) detector quality
    auc = {}
    for lab in ("crackle", "wheeze"):
        oof = np.zeros(len(ev))
        for tr, te in GroupKFold(5).split(E, ev[lab], ev.patient):
            oof[te] = fit_head(E[tr], ev[lab].values[tr], 0.01).predict_proba(E[te])[:, 1]
        auc[lab] = round(float(roc_auc_score(ev[lab], oof)), 4)
    res["detector_auc_sprsound_patient_cv"] = auc
    dets_all = D.detectors()
    kr = D.R[D.R.source == "kauh"]
    kf = D.det_features(dets_all, kr.rec_g.values)
    snd = kr["sound"].fillna("").str.upper()
    ext = {}
    for name, col, flag in (("crackle", 0, snd.str.contains("C")), ("wheeze", 3, snd.str.contains("W"))):
        if flag.any() and (~flag).any():
            ext[f"{name}_auc_kauh_recordings"] = round(float(roc_auc_score(flag, kf[:, col])), 4)
    res["detector_external_kauh"] = ext
    log.info("detector: %s external %s", auc, ext)

    # 2) diagnosis
    R = D.R[D.R.y.notna()].reset_index(drop=True)
    row = {r: i for i, r in enumerate(R.rec_g)}
    wm = np.isin(D.wrec, R.rec_g.values)
    X, wrec = D.emb[wm], D.wrec[wm]
    idx = np.array([row[r] for r in wrec])
    y, pat, src = R.y.values[idx].astype(int), R.patient.values[idx], R.source.values[idx]
    res["data"] = {s: {LUNG_SOUND_CLASSES[c]: int(R[(R.source == s) & (R.y == c)].patient.nunique())
                       for c in range(3)} for s in SOURCES}
    log.info("patients per source/class: %s", res["data"])

    def det_cross_fit(recs):
        recs = np.unique(recs)
        out = np.zeros((len(recs), 6), np.float32)
        p_of = R.set_index("rec_g").loc[recs].patient.values
        for _, b in GroupKFold(3).split(recs, groups=p_of):
            out[b] = D.det_features(D.detectors(exclude_patients=set(p_of[b])), recs[b])
        return dict(zip(recs, out))

    def predict(tr, te, kind, C):
        if kind == "panns":
            return fit_head(X[tr], y[tr], C).predict_proba(X[te])
        ftr = det_cross_fit(wrec[tr])
        te_recs = np.unique(wrec[te])
        fte = dict(zip(te_recs, D.det_features(
            D.detectors(exclude_patients=set(R.set_index("rec_g").loc[te_recs].patient)), te_recs)))
        Xtr = np.hstack([X[tr], DET_SCALE * np.stack([ftr[r] for r in wrec[tr]])])
        Xte = np.hstack([X[te], DET_SCALE * np.stack([fte[r] for r in wrec[te]])])
        return fit_head(Xtr, y[tr], C).predict_proba(Xte)

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, pat))
    cv = {}
    for kind, C in (("panns", 0.001), ("panns", 0.003), ("panns", 0.01), ("panns+detector", 0.003)):
        oof = np.zeros((len(y), 3))
        for tr, te in folds:
            oof[te] = predict(tr, te, kind, C)
        key = f"{kind}_C{C}"
        cv[key] = {"pooled_patient": summary(y, oof, pat), "pooled_recording": summary(y, oof, wrec)}
        for s in SOURCES:
            m = src == s
            cv[key][f"{s}_patient"] = summary(y[m], oof[m], pat[m])
        log.info("%s %s", key, {k: v["balanced_accuracy"] for k, v in cv[key].items()})
    res["cv"] = cv
    best = max(cv, key=lambda k: cv[k]["pooled_patient"]["balanced_accuracy"])
    res["selected"] = best
    kind, C = best.rsplit("_C", 1)[0], float(best.rsplit("_C", 1)[1])

    # 3) leave one dataset out
    lodo = {}
    for s in SOURCES:
        te, tr = np.where(src == s)[0], np.where(src != s)[0]
        lodo[f"test_on_{s}"] = summary(y[te], predict(tr, te, kind, C), pat[te])
        log.info("LODO %s: %s", s, lodo[f"test_on_{s}"])
    res["leave_one_dataset_out"] = lodo

    # 4) asthma as its own class
    y4 = y.copy(); y4[R.asthma.values[idx]] = 3
    oof = np.zeros((len(y4), 4))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y4, pat):
        oof[te] = fit_head(X[tr], y4[tr], C).predict_proba(X[te])
    res["four_class_with_asthma"] = summary(y4, oof, pat)
    log.info("4-class: %s", res["four_class_with_asthma"])

    # final fit
    dets = D.detectors()
    heads = {"crackle": dets[0], "wheeze": dets[1]}
    use_det = kind == "panns+detector"
    Xf = X
    if use_det:
        f = det_cross_fit(wrec)
        Xf = np.hstack([X, DET_SCALE * np.stack([f[r] for r in wrec])])
    heads["diagnosis"] = fit_head(Xf, y, C)
    save_heads(LUNG_SOUND_PANNS_MODEL_PATH, heads, {
        "task": "lung", "panns": "cnn14_16k", "classes": [LUNG_SOUND_CLASSES[i] for i in range(3)],
        "use_detector_features": use_det, "C": C, "selected": best,
        "cv_pooled_patient": cv[best]["pooled_patient"]})
    log.info("saved %s (%s)", LUNG_SOUND_PANNS_MODEL_PATH, best)
    return res


# ── cough ───────────────────────────────────────────────────────────────────

def cough_metadata(m):
    age = pd.to_numeric(m.age, errors="coerce")
    med = float(age.median())
    return np.stack([age.fillna(med) / 100, age.isna(), m.gender == "male", m.gender == "female",
                     m.respiratory_condition.astype(str) == "True", m.respiratory_condition.isna(),
                     m.fever_muscle_pain.astype(str) == "True", m.fever_muscle_pain.isna()],
                    axis=1).astype(np.float32), med


def fit_cough(X, p, C, soft):
    if soft:
        X2, y2, w = np.vstack([X, X]), np.r_[np.zeros(len(X)), np.ones(len(X))], np.r_[1 - p, p]
    else:
        m = p != 0.5
        X2, y2, w = X[m], (p[m] > 0.5).astype(int), np.ones(int(m.sum()))
    keep = w > 0
    X2, y2, w = X2[keep], y2[keep], w[keep]
    for c in (0, 1):
        w[y2 == c] *= len(w) / (2 * w[y2 == c].sum())
    return fit_head(X2, y2, C, sample_weight=w, balanced=False)


def cough_experiments(feat_dir: Path):
    M = pd.read_csv(feat_dir / "cough_meta.csv")
    F = np.load(feat_dir / "cough_feats.npz")
    meta, age_median = cough_metadata(M)
    p = M.p_wet.values
    hard = np.where(p > .5, 1, np.where(p < .5, 0, -1))
    feats = {
        "full": F["emb_full"].astype(np.float32),
        "segmented": F["emb_seg"].astype(np.float32),
        "segmented+stats": np.hstack([F["emb_seg"].astype(np.float32), F["segstats"]]),
        "segmented+stats+metadata": np.hstack([F["emb_seg"].astype(np.float32), F["segstats"], meta]),
    }
    res = {"clips": int(len(p)), "dry_wet_tied": [int((hard == k).sum()) for k in (0, 1, -1)], "cv": {}}
    strat = np.where(hard < 0, 2, hard)
    for name, soft, C in (("full", False, 0.003), ("segmented", False, 0.003), ("segmented", True, 0.003),
                          ("segmented", True, 0.001), ("segmented", True, 0.01),
                          ("segmented+stats", True, 0.003), ("segmented+stats+metadata", True, 0.003)):
        X = feats[name]
        bas, aucs, recs = [], [], []
        for seed in (42, 1, 2):
            oof = np.zeros(len(p))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strat):
                oof[te] = fit_cough(X[tr], p[tr], C, soft).predict_proba(X[te])[:, 1]
            m = hard >= 0
            bas.append(balanced_accuracy_score(hard[m], oof[m] > .5))
            aucs.append(roc_auc_score(hard[m], oof[m]))
            recs.append(recall_score(hard[m], oof[m] > .5, average=None))
        key = f"{name}_{'soft' if soft else 'hard'}_C{C}"
        res["cv"][key] = {"balanced_accuracy": round(float(np.mean(bas)), 4),
                          "balanced_accuracy_3_seeds": [round(float(b), 4) for b in bas],
                          "auc": round(float(np.mean(aucs)), 4),
                          "recall_dry_wet": [round(float(x), 3) for x in np.mean(recs, 0)]}
        log.info("cough %s %s", key, res["cv"][key])
    best = max(res["cv"], key=lambda k: res["cv"][k]["balanced_accuracy"])
    res["selected"] = best
    name, soft, C = best.split("_")[0], "_soft_" in best, float(best.rsplit("_C", 1)[1])
    head = fit_cough(feats[name], p, C, soft)
    save_heads(COUGH_PANNS_MODEL_PATH, {"cough": head}, {
        "task": "cough", "panns": "cnn14_16k", "classes": ["cough_dry", "cough_wet"],
        "segmented": name != "full", "use_segment_stats": "stats" in name,
        "use_metadata": "metadata" in name, "age_median": age_median, "soft_labels": soft, "C": C,
        "selected": best, "cv": res["cv"][best]})
    log.info("saved %s (%s)", COUGH_PANNS_MODEL_PATH, best)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", type=Path, default=PROCESSED_DIR / "panns")
    ap.add_argument("--only", choices=["lung", "cough"])
    a = ap.parse_args()
    t0 = time.time()
    out_path = MODELS_DIR / "pretrained_metrics.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    if a.only in (None, "cough"):
        results["cough"] = cough_experiments(a.features_dir)
    if a.only in (None, "lung"):
        results["lung"] = lung_experiments(LungData(a.features_dir))
    out_path.write_text(json.dumps(results, indent=1))
    log.info("done in %.0fs -> %s", time.time() - t0, out_path)


if __name__ == "__main__":
    main()

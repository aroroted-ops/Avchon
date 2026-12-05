"""
Train the audio models on real public data.

    python prepare_datasets.py --download        # once
    python train_audio_model.py --task lung      # ICBHI -> healthy / chronic / acute
    python train_audio_model.py --task cough     # COUGHVID -> dry / wet

What it does
1. Grouped, stratified k-fold cross-validation. For the lung model the groups
   are patients, so no patient ever appears in both train and test; that is
   the only honest way to measure ICBHI performance.
2. Reports balanced accuracy, macro-F1, per-class recall and the confusion
   matrix (per recording and, for ICBHI, per patient). The linear model
   (logistic regression on log-mel band statistics) is always evaluated;
   with --arch cnn the CNN is evaluated next to it.
3. Trains the final model on all data and saves portable weights to
   ml_models/weights/<task>_model.npz plus a <task>_metrics.json report.
"""

import argparse
import json
import logging
import time
from collections import defaultdict

import numpy as np

from config import (
    PROCESSED_DIR, LUNG_SOUND_CLASSES, COUGH_CLASSES,
    LUNG_SOUND_MODEL_PATH, COUGH_MODEL_PATH, BATCH_SIZE, LEARNING_RATE,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train_audio")

TASKS = {
    "lung": dict(features="lung_sound_features.npz", classes=LUNG_SOUND_CLASSES,
                 out=LUNG_SOUND_MODEL_PATH, grouped=True, default_arch="linear"),
    "cough": dict(features="cough_features.npz", classes=COUGH_CLASSES,
                  out=COUGH_MODEL_PATH, grouped=False, default_arch="linear"),
}


# ── data / weights ──────────────────────────────────────────────────────────

def load_task(task):
    d = np.load(PROCESSED_DIR / TASKS[task]["features"])
    X = d["X"]
    y = d["y"].astype(int)
    groups = d["groups"]
    recording = d["recording"] if "recording" in d.files else groups
    return X, y, groups, recording


def sample_weights(y, groups, n_classes):
    """Each class gets equal total weight; within a class each group (patient) does too."""
    w = np.zeros(len(y), dtype=np.float32)
    for c in range(n_classes):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        g_in_c = np.unique(groups[idx])
        for g in g_in_c:
            gi = idx[groups[idx] == g]
            w[gi] = 1.0 / (len(g_in_c) * len(gi))
    return w * len(y) / w.sum() if w.sum() else w  # mean weight 1


def spec_augment(x):
    import tensorflow as tf

    x = tf.cast(x, tf.float32)
    n_mels, n_frames = x.shape[0], x.shape[1]
    # random circular time shift
    x = tf.roll(x, shift=tf.random.uniform([], 0, n_frames, dtype=tf.int32), axis=1)
    # random gain in the normalised dB domain
    x = tf.clip_by_value(x + tf.random.uniform([], -0.08, 0.08), 0.0, 1.0)
    for _ in range(2):  # frequency masks
        f = tf.random.uniform([], 0, 16, dtype=tf.int32)
        f0 = tf.random.uniform([], 0, n_mels - f, dtype=tf.int32)
        mask = tf.concat([tf.ones([f0, n_frames, 1]), tf.zeros([f, n_frames, 1]),
                          tf.ones([n_mels - f0 - f, n_frames, 1])], axis=0)
        x = x * mask
    for _ in range(2):  # time masks
        t = tf.random.uniform([], 0, 40, dtype=tf.int32)
        t0 = tf.random.uniform([], 0, n_frames - t, dtype=tf.int32)
        mask = tf.concat([tf.ones([n_mels, t0, 1]), tf.zeros([n_mels, t, 1]),
                          tf.ones([n_mels, n_frames - t0 - t, 1])], axis=1)
        x = x * mask
    return x


def make_dataset(X, y, w, n_classes, train):
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((X, tf.one_hot(y, n_classes), w))
    if train:
        ds = ds.shuffle(len(X), reshuffle_each_iteration=True)
        ds = ds.map(lambda a, b, c: (spec_augment(a), b, c), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda a, b, c: (tf.cast(a, tf.float32), b, c))
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ── model fit ───────────────────────────────────────────────────────────────

def fit(X_tr, y_tr, g_tr, n_classes, epochs, X_val=None, y_val=None, g_val=None, seed=0):
    import tensorflow as tf
    from ml_models.audio_networks import build_audio_cnn

    tf.keras.utils.set_random_seed(seed)
    model = build_audio_cnn(X_tr.shape[1:], n_classes)
    steps = int(np.ceil(len(X_tr) / BATCH_SIZE)) * epochs
    lr = tf.keras.optimizers.schedules.CosineDecay(LEARNING_RATE, steps, alpha=0.05)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                  weighted_metrics=["accuracy"])
    callbacks, val = [], None
    if X_val is not None:
        val = make_dataset(X_val, y_val, sample_weights(y_val, g_val, n_classes), n_classes, False)
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True))
    hist = model.fit(make_dataset(X_tr, y_tr, sample_weights(y_tr, g_tr, n_classes), n_classes, True),
                     validation_data=val, epochs=epochs, callbacks=callbacks, verbose=2)
    best_epoch = int(np.argmin(hist.history["val_loss"])) + 1 if val is not None else epochs
    return model, best_epoch


def aggregate(prob, keys):
    """Average window probabilities per recording / patient."""
    acc = defaultdict(list)
    for p, k in zip(prob, keys):
        acc[k].append(p)
    ks = list(acc)
    return ks, np.array([np.mean(acc[k], axis=0) for k in ks])


def report(y_true, y_pred, names):
    from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix, recall_score
    labels = list(range(len(names)))
    return {
        "n": int(len(y_true)),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)), 4),
        "recall": {n: round(float(r), 4) for n, r in zip(
            names, recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0))},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def cv_splits(y, groups, folds, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    return StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y, groups)


def linear_oof(X, y, groups, folds, seed, C):
    from ml_models.linear_audio import LinearAudioClassifier
    oof = np.zeros((len(X), int(y.max()) + 1), dtype=np.float32)
    for tr, te in cv_splits(y, groups, folds, seed):
        oof[te] = LinearAudioClassifier.fit(X[tr], y[tr], C=C).predict(X[te])
    return oof


def cnn_oof(X, y, groups, folds, epochs, n_classes):
    from sklearn.model_selection import GroupShuffleSplit
    oof = np.zeros((len(X), n_classes), dtype=np.float32)
    best_epochs = []
    for k, (tr, te) in enumerate(cv_splits(y, groups, folds, 42)):
        t0 = time.time()
        # inner split of the training groups, used only for early stopping
        inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=k)
        itr, iva = next(inner.split(X[tr], y[tr], groups[tr]))
        itr, iva = tr[itr], tr[iva]
        model, be = fit(X[itr], y[itr], groups[itr], n_classes, epochs,
                        X[iva], y[iva], groups[iva], seed=k)
        best_epochs.append(be)
        oof[te] = model.predict(X[te].astype(np.float32), batch_size=64, verbose=0)
        log.info("CNN fold %d/%d done in %.0fs (best epoch %d)", k + 1, folds, time.time() - t0, be)
    return oof, best_epochs


def summarise(oof, y, levels, names):
    out = {}
    for level, keys in levels:
        ks, p = aggregate(oof, keys)
        truth = dict(zip(keys, y))
        out[level] = report(np.array([truth[k] for k in ks]), p.argmax(1), names)
    return out


# ── main ────────────────────────────────────────────────────────────────────

def run(task, arch, folds, epochs, C, final_only=False):
    from ml_models.audio_networks import save_model_npz
    from ml_models.linear_audio import LinearAudioClassifier

    cfg = TASKS[task]
    names = [cfg["classes"][i] for i in range(len(cfg["classes"]))]
    n_classes = len(names)
    X, y, groups, recording = load_task(task)
    log.info("%s: %d windows, %d recordings, %d groups, class counts %s", task, len(X),
             len(np.unique(recording)), len(np.unique(groups)), np.bincount(y).tolist())
    levels = [("recording", recording)] + ([("patient", groups)] if cfg["grouped"] else [])

    metrics = {"task": task, "classes": names, "arch": arch, "folds": folds,
               "grouping": "patient" if cfg["grouped"] else "recording"}
    best_epochs = []
    if not final_only:
        # linear model: cheap, so repeat CV over 3 shuffles to show the spread
        runs = []
        for seed in (42, 1, 2):
            runs.append(summarise(linear_oof(X, y, groups, folds, seed, C), y, levels, names))
        metrics["linear"] = runs[0]
        metrics["linear_balanced_accuracy_3_seeds"] = {
            lvl: [r[lvl]["balanced_accuracy"] for r in runs] for lvl, _ in levels}
        log.info("Linear CV: %s", json.dumps(metrics["linear_balanced_accuracy_3_seeds"]))
        if arch == "cnn":
            oof, best_epochs = cnn_oof(X, y, groups, folds, epochs, n_classes)
            metrics["cnn"] = summarise(oof, y, levels, names)
            metrics["best_epochs"] = best_epochs
        log.info("CV results:\n%s", json.dumps({k: metrics[k] for k in ("linear", "cnn")
                                                 if k in metrics}, indent=1))

    meta = {"task": task, "classes": names, "input_shape": list(X.shape[1:]),
            "cv": metrics.get(arch)}
    if arch == "linear":
        model = LinearAudioClassifier.fit(X, y, C=C, metadata=meta)
        model.save(cfg["out"])
    else:
        final_epochs = int(np.median(best_epochs)) + 2 if best_epochs else epochs
        log.info("Training final CNN on all data for %d epochs", final_epochs)
        model, _ = fit(X, y, groups, n_classes, final_epochs, seed=123)
        meta["trained_epochs"] = metrics["final_epochs"] = final_epochs
        save_model_npz(model, cfg["out"], dict(meta, arch="cnn"))
    with open(cfg["out"].with_name(f"{task}_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    log.info("Saved %s", cfg["out"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--arch", choices=["linear", "cnn"], default=None,
                    help="default: linear (matched or beat the CNN in cross-validation for both tasks)")
    ap.add_argument("--C", type=float, default=0.05, help="linear model regularisation")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--final-only", action="store_true", help="skip cross-validation")
    a = ap.parse_args()
    arch = a.arch or TASKS[a.task]["default_arch"]
    run(a.task, arch, a.folds, a.epochs, a.C, a.final_only)

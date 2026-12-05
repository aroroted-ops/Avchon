"""
CNN architecture for the lung-sound and cough models, plus portable weight I/O.

Weights are stored as a plain .npz (one array per weight tensor, in layer
order) together with a small JSON-able metadata dict. The architecture is
rebuilt in code before loading, so the files load on TensorFlow 2.14
(Keras 2) as well as TF 2.16+ (Keras 3), unlike .h5 / .keras files.
"""

import json
from pathlib import Path

import numpy as np


def build_audio_cnn(input_shape, n_classes, dropout=0.3):
    import tensorflow as tf
    from tensorflow.keras import layers

    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(24, 5, strides=2, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Activation("relu")(x)
    for filters in (32, 64, 96, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation("relu")(x)
        if filters != 128:
            x = layers.MaxPooling2D(2)(x)
        x = layers.SpatialDropout2D(0.1)(x)
    # global average pooling -> insensitive to where in the window a sound occurs
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out)


def save_model_npz(model, path, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = model.get_weights()
    arrays = {f"w{i:03d}": w for i, w in enumerate(weights)}
    arrays["metadata"] = np.array(json.dumps(metadata))
    np.savez_compressed(path, **arrays)


def load_model_npz(path):
    """Return (keras model, metadata dict)."""
    data = np.load(path, allow_pickle=False)
    metadata = json.loads(str(data["metadata"]))
    model = build_audio_cnn(tuple(metadata["input_shape"]), len(metadata["classes"]))
    keys = sorted(k for k in data.files if k.startswith("w"))
    model.set_weights([data[k] for k in keys])
    return model, metadata

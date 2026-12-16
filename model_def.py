"""The SleepSens network, defined in code.

app.py uses this as a fallback: if the saved .keras file was written by a newer Keras than the one
installed (the 'input_axes' error), the app rebuilds the same network here and loads only the
trained weights, which works across Keras versions.
KEEP THIS IDENTICAL to the model cell in SleepSens_Training.ipynb.
"""
import tensorflow as tf

from signal_utils import N_BINS, N_CONTEXT

L = tf.keras.layers


def build_model():
    return tf.keras.Sequential([
        L.Input(shape=(N_BINS, N_CONTEXT)),
        L.GaussianNoise(0.1),
        L.Conv1D(32, 5, padding="same", activation="relu"),
        L.BatchNormalization(),
        L.MaxPooling1D(2),
        L.Conv1D(64, 5, padding="same", activation="relu"),
        L.BatchNormalization(),
        L.MaxPooling1D(2),
        L.Conv1D(128, 3, padding="same", activation="relu"),
        L.BatchNormalization(),
        L.Flatten(),
        L.Dropout(0.5),
        L.Dense(64, activation="relu"),
        L.Dense(5, activation="softmax"),
    ])

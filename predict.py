"""
predict.py
----------
Loads the trained CNN and turns audio into predictions.

Everything here reuses audio_processing.py, so inference sees exactly the same
features the model was trained on. Nothing is hardcoded: if the model files are
missing, ModelNotFoundError is raised and the app shows an informative message.
"""

import json
import os

import numpy as np

import audio_processing as ap

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "soundsense_model.keras")
LABEL_MAP_PATH = os.path.join(MODELS_DIR, "label_map.json")
NORM_PATH = os.path.join(MODELS_DIR, "norm_stats.npz")

# Below this top probability the app reports "Unknown sound". A softmax model
# always picks one of its 10 classes, so a threshold is the simplest honest way
# to flag sounds that are probably not in the training set.
DEFAULT_UNKNOWN_THRESHOLD = 0.60


class ModelNotFoundError(Exception):
    """Raised when the trained model or its companion files are missing."""


class SoundSenseModel:
    """Bundle of the Keras model, label names and normalization statistics."""

    def __init__(self, models_dir=MODELS_DIR):
        paths = {
            "model": os.path.join(models_dir, "soundsense_model.keras"),
            "labels": os.path.join(models_dir, "label_map.json"),
            "norm": os.path.join(models_dir, "norm_stats.npz"),
        }
        missing = [os.path.basename(p) for p in paths.values() if not os.path.isfile(p)]
        if missing:
            raise ModelNotFoundError(
                "Missing file(s): " + ", ".join(missing) +
                ". Run notebooks/model_training.ipynb and copy the generated "
                "files into the models/ folder."
            )
        # imported here so that pages that do not need TensorFlow stay fast
        from tensorflow import keras

        self.model = keras.models.load_model(paths["model"])
        with open(paths["labels"]) as f:
            label_map = json.load(f)
        self.class_names = [k for k, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
        self.display_names = [ap.display_name(c) for c in self.class_names]
        stats = np.load(paths["norm"])
        self.mean, self.std = float(stats["mean"]), float(stats["std"])
        self._cam_model = None

    # ------------------------------------------------------------------ core
    def _features(self, y):
        """Waveform -> (log_mel, model_input) using the shared pipeline."""
        log_mel = ap.waveform_to_logmel(y)
        x = ap.standardize(log_mel, self.mean, self.std)[np.newaxis]
        return log_mel, x

    def predict_waveform(self, y, threshold=DEFAULT_UNKNOWN_THRESHOLD):
        """Classify one waveform (first 5 s are used; shorter clips are padded).

        Returns a dict with: probabilities, top3 [(name, prob)], label,
        confidence, is_unknown, log_mel.
        """
        log_mel, x = self._features(y)
        probs = self.model.predict(x, verbose=0)[0]
        order = np.argsort(probs)[::-1]
        top3 = [(self.display_names[i], float(probs[i])) for i in order[:3]]
        return {
            "probabilities": probs,
            "top3": top3,
            "label": self.display_names[order[0]],
            "class_index": int(order[0]),
            "confidence": float(probs[order[0]]),
            "is_unknown": bool(probs[order[0]] < threshold),
            "log_mel": log_mel,
        }

    def predict_file(self, path, threshold=DEFAULT_UNKNOWN_THRESHOLD):
        """Load an audio file (WAV/MP3) and classify it."""
        return self.predict_waveform(ap.load_audio(path), threshold)

    def predict_timeline(self, y, hop_seconds=2.5):
        """Classify overlapping 5 s windows of a long recording.

        Returns a list of dicts: start, end, label, confidence, probabilities.
        """
        rows = []
        for start, window in ap.split_into_windows(y, hop_seconds):
            _, x = self._features(window)
            probs = self.model.predict(x, verbose=0)[0]
            i = int(np.argmax(probs))
            rows.append({"start": start, "end": start + ap.DURATION,
                         "label": self.display_names[i], "confidence": float(probs[i]),
                         "probabilities": probs})
        return rows

    # -------------------------------------------------------------- Grad-CAM
    def grad_cam(self, y, class_index=None):
        """Grad-CAM heatmap over the log-Mel spectrogram.

        Shows which time-frequency regions pushed the model toward a class: the
        gradient of the class score with respect to the last conv layer's maps
        is averaged into one weight per map; the weighted maps are summed and
        ReLU'd. It is an approximate explanation, not proof of what the model
        'understands'.

        Returns (heatmap resized to (N_MELS, N_FRAMES) in [0, 1], class_index).
        """
        import tensorflow as tf

        if self._cam_model is None:
            self._cam_model = tf.keras.Model(
                self.model.inputs,
                [self.model.get_layer("last_relu").output, self.model.output],
            )
        _, x = self._features(y)
        with tf.GradientTape() as tape:
            fmap, preds = self._cam_model([x], training=False)
            if class_index is None:
                class_index = int(tf.argmax(preds[0]))
            score = preds[:, class_index]
        grads = tape.gradient(score, fmap)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * fmap, axis=-1))[0].numpy()
        cam = np.array(tf.image.resize(cam[..., np.newaxis], (ap.N_MELS, ap.N_FRAMES)))[..., 0]
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam, class_index

# SoundSense AI - Environmental Sound Classification and Recognition

A Deep Learning mini-project: a **CNN trained from scratch** classifies 5-second environmental recordings into
10 classes (ESC-10 subset of ESC-50) using **log-Mel spectrograms**, with a Streamlit web app for upload,
live recording, visualization and explainability. No pretrained audio models, no hardcoded predictions.


# SoundSense AI – Environmental Sound Classification Using CNN

🚀 **Live Demo:** [Try SoundSense AI](https://soundsense-using-cnn-bclb2vrwbsu6aw2lvg3hwz.streamlit.app/)


## Results (from the included training run)

Official folds: train = 1-3 (240 clips), validation = 4 (80), test = 5 (80). Numbers come from
`results/metrics.json`, written by the notebook. A re-run can differ slightly (hardware, library versions).

| Split | Accuracy |
|---|---|
| Training (clean, no augmentation) | 89.6% |
| Validation | 85.0% |
| **Test** | **82.5%** (macro precision 0.860, recall 0.825, F1 0.822) |

| Model (same folds) | Test accuracy |
|---|---|
| CNN on log-Mel (ours) | 82.5% |
| SVM on MFCC statistics (baseline) | 80.0% |

The CNN's 2.5-point lead equals two test clips, so it is **not** a clear win over the baseline on this small test set.
Noise test (white noise added to test clips): CNN 85.0% at 30 dB SNR, 78.8% at 20 dB, 37.5% at 10 dB.
Weakest classes: Dog (F1 0.625) and Sneezing (recall 0.50). See `results/` for all graphs.

## Project structure

| Path | Purpose |
|---|---|
| `audio_processing.py` | The single preprocessing pipeline (load, mono, 22,050 Hz, 5 s, normalize, log-Mel, standardize). Used by training **and** the app. |
| `notebooks/model_training.ipynb` | Dataset selection and checks, features, augmentation, CNN, training, evaluation, SVM baseline, noise test, error analysis. |
| `predict.py` | Loads the saved model; prediction, top-3, unknown-sound threshold, sliding-window timeline, Grad-CAM. |
| `app.py` | Streamlit interface (6 pages). |
| `models/soundsense_model.keras` | Trained CNN (best validation loss). |
| `models/label_map.json` | Class name to index mapping. |
| `models/norm_stats.npz` | Mean/std of the **training set**, reused at inference. |
| `results/` | Graphs, `classification_report.txt`, `metrics.json`, `history.json`, CSV tables. |
| `.streamlit/config.toml` | App theme. |
| `requirements.txt`, `.gitignore` | Dependencies; files excluded from git (dataset, feature arrays). |

## Run the app (VS Code / terminal)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. To use the "held-out test clip" picker, also download the dataset (below).
MP3 decoding needs `soundfile` with libsndfile 1.1+ (included in current wheels).

## Re-train (Google Colab)

1. Runtime > Change runtime type > GPU.
2. Upload `audio_processing.py` and `notebooks/model_training.ipynb`.
3. In a cell: `!pip install -q librosa soundfile seaborn` and `!git clone --depth 1 https://github.com/karolpiczak/ESC-50.git`
4. Run all cells. Download `models/` and `results/` and place them in the project folder.

Local dataset download: `git clone --depth 1 https://github.com/karolpiczak/ESC-50.git dataset/ESC-50`

## Method summary

1. **Preprocessing:** mono, 22,050 Hz, exactly 5 s, peak normalization, 128-band Mel spectrogram (FFT 2048, hop 512), power to dB (80 dB range), standardization with training-set statistics. Input shape 128 x 216 x 1.
2. **No leakage:** official folds; a notebook assertion checks that no source recording appears in two splits; normalization statistics come from training clips only; the test fold is evaluated once.
3. **Augmentation (training only):** random time shift (+-1 s), noise at 15-40 dB SNR, time/frequency masking; 4 extra copies per clip (240 to 1,200 samples).
4. **CNN:** 3 x [Conv-BatchNorm-ReLU-MaxPool-Dropout] (16, 32, 64 filters), a fourth conv block (128, kept for Grad-CAM), global average pooling, dropout, Dense(64), Dense(10, softmax). About 107k parameters. Adam, categorical cross-entropy, early stopping, best-model checkpoint, learning-rate reduction.
5. **App extras:** Grad-CAM, live microphone input, "Unknown sound" threshold, sliding-window timeline for long audio.

## Limitations (be upfront about these)

- Only 240 original training clips; overfitting is reduced, not eliminated. The test set has 80 clips, so one clip is 1.25 percentage points.
- One fixed fold split, not the 5-fold average of the ESC protocol (cross-validation was not run).
- Closed-set classifier: the confidence threshold flags many unfamiliar sounds, but not all. In testing, a pure 440 Hz tone was labelled "Rooster" (97%) and white noise "Rain" (96%).
- Noise robustness drops sharply below about 20 dB SNR.
- Grad-CAM is an approximate explanation, not proof of what the model "understands".

## Credits

Dataset: K. J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015 (https://github.com/karolpiczak/ESC-50).

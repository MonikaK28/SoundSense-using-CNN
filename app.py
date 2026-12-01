"""
app.py - SoundSense AI: Environmental Sound Recognition (Streamlit)

Run with:   streamlit run app.py

Pages: Home, Classify, Visualization, Explainability, Model Performance, Dataset Info.
Every number and picture comes from the trained model or from files written by
notebooks/model_training.ipynb. If a file is missing the page says so instead of
showing placeholder results.
"""

import hashlib
import json
import math
import os
import tempfile

import matplotlib

matplotlib.use("Agg")
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import audio_processing as ap
from predict import DEFAULT_UNKNOWN_THRESHOLD, ModelNotFoundError, SoundSenseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
AUDIO_DIR = os.path.join(BASE_DIR, "dataset", "ESC-50", "audio")

TEAL, AMBER, NAVY, GREY, PAPER = "#0F7B8A", "#E8A33D", "#12263A", "#5B6B7B", "#F3F5F7"

st.set_page_config(page_title="SoundSense AI", page_icon="🔊", layout="wide")

plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": NAVY, "text.color": NAVY,
    "xtick.color": GREY, "ytick.color": GREY, "font.size": 9,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

# ------------------------------------------------------------------ styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Source+Sans+3:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label { font-family: 'Source Sans 3', 'Segoe UI', sans-serif; }
h1, h2, h3, .display { font-family: 'Bricolage Grotesque', 'Segoe UI', sans-serif !important; letter-spacing: -0.01em; color: #12263A; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stSidebar"] { background: #12263A; }
[data-testid="stSidebar"] * { color: #E8EEF3; }
[data-testid="stSidebar"] .stRadio label p { font-size: 1.02rem; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.15); }
.brand { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.45rem; color: #fff; line-height: 1.1; }
.brand span { color: #E8A33D; }
.brand-sub { font-size: 0.82rem; color: #9FB3C4; margin-top: 2px; }
.pill { display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
.pill-ok { background: rgba(15,123,138,0.25); color: #7FD6E2 !important; }
.pill-bad { background: rgba(232,163,61,0.25); color: #F4C57B !important; }

.hero { position: relative; overflow: hidden; border-radius: 18px; padding: 2.4rem 2.4rem 2rem;
        background: linear-gradient(120deg, #12263A 0%, #0F4C5C 60%, #0F7B8A 100%); color: #fff; margin-bottom: 1.6rem; }
.hero h1 { color: #fff !important; font-size: 2.5rem; margin: 0 0 .4rem 0; }
.hero p { color: #D5E3EA; font-size: 1.08rem; max-width: 640px; margin: 0; }
.hero .eyebrow { color: #E8A33D; font-weight: 600; letter-spacing: .12em; font-size: .78rem; text-transform: uppercase; margin-bottom: .5rem; }
.bars { display:flex; align-items:flex-end; gap:4px; height: 54px; margin-top: 1.4rem; }
.bars span { width: 6px; border-radius: 3px; background: linear-gradient(to top, #0F7B8A, #E8A33D); opacity: .9; }

.card { background:#fff; border:1px solid #DCE3E9; border-radius: 14px; padding: 1.1rem 1.25rem; height: 100%; }
.card h4 { margin: 0 0 .35rem 0; font-family: 'Bricolage Grotesque', sans-serif; color:#12263A; font-size: 1.05rem; }
.card p { margin: 0; color: #46586A; font-size: .95rem; }
.step-no { display:inline-block; width: 26px; height: 26px; line-height: 26px; text-align:center; border-radius: 50%;
           background:#0F7B8A; color:#fff; font-weight:600; font-size:.85rem; margin-bottom:.5rem; }
.chip { display:inline-block; margin: 4px 6px 4px 0; padding: 6px 14px; border-radius: 999px; background:#fff;
        border:1px solid #CBD6DE; font-weight:500; color:#12263A; }

.result { border-radius: 16px; padding: 1.4rem 1.5rem; background:#fff; border:1px solid #DCE3E9; border-left: 8px solid #0F7B8A; }
.result.unknown { border-left-color: #E8A33D; background: #FFF9EE; }
.result .eyebrow { color:#5B6B7B; font-size:.78rem; text-transform:uppercase; letter-spacing:.12em; font-weight:600; }
.result .name { font-family:'Bricolage Grotesque',sans-serif; font-weight:700; font-size: 2.3rem; color:#12263A; line-height:1.1; margin:.2rem 0; }
.result .conf { font-size: 1.1rem; color:#0F7B8A; font-weight:600; }
.result.unknown .conf { color:#9A6A12; }
.bar-row { margin: .55rem 0; }
.bar-label { display:flex; justify-content:space-between; font-size:.95rem; color:#12263A; margin-bottom:3px; }
.bar-track { background:#E6ECF0; border-radius: 6px; height: 12px; overflow:hidden; }
.bar-fill { height: 100%; border-radius: 6px; background: linear-gradient(90deg, #0F7B8A, #38A9B8); }
.bar-fill.first { background: linear-gradient(90deg, #0F7B8A, #E8A33D); }
.stat { background:#fff; border:1px solid #DCE3E9; border-radius: 12px; padding: .7rem 1rem; }
.stat .k { font-size:.75rem; color:#5B6B7B; text-transform:uppercase; letter-spacing:.1em; font-weight:600; }
.stat .v { font-family:'Bricolage Grotesque',sans-serif; font-size:1.5rem; color:#12263A; font-weight:700; }
.note { color:#5B6B7B; font-size:.9rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading the trained CNN...")
def load_model():
    """Load the trained model once. Returns (model, error_message)."""
    try:
        return SoundSenseModel(), None
    except ModelNotFoundError as exc:
        return None, str(exc)
    except Exception as exc:  # corrupted file, version mismatch, ...
        return None, f"The model file could not be loaded: {exc}"


def rpath(name):
    return os.path.join(RESULTS_DIR, name)


def read_json(name):
    try:
        with open(rpath(name)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_text(name):
    try:
        with open(rpath(name)) as f:
            return f.read()
    except OSError:
        return None


def read_csv(name):
    try:
        return pd.read_csv(rpath(name))
    except (OSError, ValueError):
        return None


def show_image(name, caption=None):
    """Show a saved result figure, or an informative message if it is missing."""
    path = rpath(name)
    if not os.path.isfile(path):
        st.info(f"`results/{name}` not found. Run `notebooks/model_training.ipynb` to generate it.")
        return
    try:
        st.image(path, caption=caption, width="stretch")
    except TypeError:  # older Streamlit versions
        st.image(path, caption=caption, use_container_width=True)


def stat(label, value):
    return f'<div class="stat"><div class="k">{label}</div><div class="v">{value}</div></div>'


def pct(x):
    return f"{100 * x:.1f}%"


# ------------------------------------------------------------------ figures
def fig_waveform(y, window=None):
    fig, ax = plt.subplots(figsize=(9, 2.6))
    t = np.arange(len(y)) / ap.SAMPLE_RATE
    ax.plot(t, y, color=TEAL, lw=0.6)
    if window is not None:
        ax.axvspan(window[0], window[1], color=AMBER, alpha=0.18, label="Analysed 5 s window")
        ax.legend(frameon=False, loc="upper right")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, t[-1] if len(t) else 1)
    fig.tight_layout()
    return fig


def fig_mel(log_mel):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    img = librosa.display.specshow(log_mel, sr=ap.SAMPLE_RATE, hop_length=ap.HOP_LENGTH,
                                   x_axis="time", y_axis="mel", cmap="magma", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.01)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz, Mel scale)")
    fig.tight_layout()
    return fig


def fig_logfreq(y):
    y = ap.normalize_amplitude(ap.fix_length(y))
    stft = np.abs(librosa.stft(y, n_fft=ap.N_FFT, hop_length=ap.HOP_LENGTH))
    db = librosa.amplitude_to_db(stft, ref=np.max, top_db=ap.TOP_DB)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    img = librosa.display.specshow(db, sr=ap.SAMPLE_RATE, hop_length=ap.HOP_LENGTH,
                                   x_axis="time", y_axis="log", cmap="magma", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.01)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz, log scale)")
    fig.tight_layout()
    return fig


def fig_cam(log_mel, cam, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    extent = [0, ap.DURATION, 0, ap.N_MELS]
    axes[0].imshow(log_mel, origin="lower", aspect="auto", cmap="magma", extent=extent)
    axes[0].set_title("Log-Mel spectrogram")
    axes[1].imshow(log_mel, origin="lower", aspect="auto", cmap="gray", extent=extent)
    axes[1].imshow(cam, origin="lower", aspect="auto", cmap="turbo", alpha=0.5, extent=extent, vmin=0, vmax=1)
    axes[1].set_title(title)
    for ax in axes:
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Mel band (low to high frequency)")
    fig.tight_layout()
    return fig


def fig_timeline(rows, display_names):
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(display_names) + 1.2))
    idx = {n: i for i, n in enumerate(display_names)}
    for r in rows:
        ax.barh(idx[r["label"]], r["end"] - r["start"], left=r["start"], height=0.6,
                color=TEAL, alpha=0.25 + 0.75 * r["confidence"])
    ax.set_yticks(range(len(display_names)))
    ax.set_yticklabels(display_names)
    ax.set_xlabel("Time (s) - each bar is a 5 s window, darker = more confident")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ audio state
def ingest(data, name, source):
    """Decode bytes into the session clip. Shows an error for invalid audio."""
    suffix = os.path.splitext(name)[1].lower() or ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        y = ap.load_audio(tmp_path)
        try:
            orig_sr, dur = ap.audio_info(tmp_path)
        except Exception:
            orig_sr, dur = None, len(y) / ap.SAMPLE_RATE
        st.session_state["clip"] = {"name": name, "bytes": data, "y": y, "orig_sr": orig_sr,
                                    "duration": float(dur), "source": source}
        st.session_state["win_start"] = 0.0
        st.session_state.pop("load_error", None)
    except ap.AudioLoadError as exc:
        st.session_state.pop("clip", None)
        st.session_state["load_error"] = f"{name}: {exc}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def maybe_ingest(source, data, name):
    """Only decode an input when it actually changed (Streamlit reruns the script a lot)."""
    key = hashlib.md5(data).hexdigest()
    seen = st.session_state.setdefault("seen", {})
    if seen.get(source) != key:
        seen[source] = key
        ingest(data, name, source)


def current_window():
    """Return (clip, 5 s window waveform) for the active clip, or (None, None)."""
    clip = st.session_state.get("clip")
    if not clip:
        return None, None
    start = int(st.session_state.get("win_start", 0.0) * ap.SAMPLE_RATE)
    return clip, clip["y"][start:start + ap.N_SAMPLES]


def need_clip():
    st.info("No audio loaded yet. Go to the **Classify** page and upload or record a sound first.")


# ------------------------------------------------------------------ sidebar
model, model_error = load_model()

with st.sidebar:
    st.markdown('<div class="brand">Sound<span>Sense</span> AI</div>'
                '<div class="brand-sub">Environmental sound recognition</div>', unsafe_allow_html=True)
    st.write("")
    page = st.radio("Navigate", ["Home", "Classify", "Visualization", "Explainability",
                                 "Model Performance", "Dataset Info"], label_visibility="collapsed")
    st.markdown("---")
    threshold = st.slider("Unknown-sound threshold", 0.30, 0.90, DEFAULT_UNKNOWN_THRESHOLD, 0.05,
                          help="If the top probability is below this value the app reports "
                               "'Unknown sound' instead of forcing one of the 10 classes.")
    if model is not None:
        st.markdown('<span class="pill pill-ok">Model loaded</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill pill-bad">Model not available</span>', unsafe_allow_html=True)


# ================================================================== HOME
def page_home():
    bars = "".join(
        f'<span style="height:{int(10 + 44 * abs(math.sin(i * 0.37) * math.cos(i * 0.11 + 1)))}px"></span>'
        for i in range(64))
    st.markdown(f"""
    <div class="hero">
      <div class="eyebrow">Deep Learning mini-project</div>
      <h1>SoundSense AI</h1>
      <p>Upload or record a short sound and a Convolutional Neural Network, trained from scratch,
         tells you which of 10 everyday sounds it hears and how confident it is.</p>
      <div class="bars">{bars}</div>
    </div>""", unsafe_allow_html=True)

    st.subheader("How the system works")
    steps = [
        ("Load", "The audio is converted to mono and resampled to 22,050 Hz."),
        ("Fix length", "Clips are padded or trimmed to exactly 5 seconds."),
        ("Mel spectrogram", "Sound becomes an image: time across, Mel frequency up, loudness as colour (in dB)."),
        ("CNN", "Convolution layers learn the visual patterns of each sound."),
        ("Softmax", "The output is a probability for each of the 10 classes."),
    ]
    cols = st.columns(5)
    for i, (col, (t, d)) in enumerate(zip(cols, steps), 1):
        col.markdown(f'<div class="card"><div class="step-no">{i}</div><h4>{t}</h4><p>{d}</p></div>',
                     unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Supported sounds")
        chips = "".join(f'<span class="chip">{n}</span>' for n in ap.DISPLAY_NAMES.values())
        st.markdown(chips, unsafe_allow_html=True)
        st.markdown('<p class="note">These are the 10 classes of the ESC-10 subset of the ESC-50 dataset. '
                    'The model only knows these sounds.</p>', unsafe_allow_html=True)
    with right:
        st.subheader("How the CNN works")
        st.markdown(
            "A spectrogram is an image, so a CNN can read it like one. Early filters pick up simple "
            "patterns such as vertical bursts or horizontal tones; deeper filters combine them into "
            "sound-specific shapes (a bark, steady rain hiss, a helicopter's rhythmic thump). "
            "Global average pooling summarises each filter, dropout reduces overfitting, and the final "
            "softmax layer turns the scores into probabilities that sum to 100%.")

    if model_error:
        st.warning(model_error)


# ================================================================== CLASSIFY
def page_classify():
    st.title("Classify a sound")
    if model is None:
        st.error(model_error)
        st.stop()

    tab_up, tab_rec = st.tabs(["Upload a file", "Record live"])
    with tab_up:
        up = st.file_uploader("WAV or MP3 file", type=["wav", "mp3"])
        if up is not None:
            maybe_ingest("upload", up.getvalue(), up.name)
    with tab_rec:
        if hasattr(st, "audio_input"):
            rec = st.audio_input("Record a sound with your microphone")
            if rec is not None:
                maybe_ingest("record", rec.getvalue(), "recording.wav")
        else:
            st.info("Live recording needs a newer Streamlit version (`pip install -U streamlit`).")

    if os.path.isdir(AUDIO_DIR) and os.path.isfile(rpath("esc10_metadata.csv")):
        with st.expander("Try a clip from the held-out test fold (never used for training)"):
            meta = pd.read_csv(rpath("esc10_metadata.csv"))
            test = meta[meta["fold"] == 5]
            label = {f"{ap.display_name(r.category)} - {r.filename}": r.filename for r in test.itertuples()}
            choice = st.selectbox("Test clip", list(label.keys()))
            if st.button("Load this clip"):
                with open(os.path.join(AUDIO_DIR, label[choice]), "rb") as f:
                    ingest(f.read(), label[choice], "sample")
                st.session_state["seen"] = {}

    if st.session_state.get("load_error"):
        st.error(st.session_state["load_error"])
        return
    clip = st.session_state.get("clip")
    if not clip:
        st.info("Upload a WAV/MP3 file or record a sound to begin.")
        return

    st.markdown(f"**{clip['name']}**")
    st.audio(clip["bytes"])

    long_clip = clip["duration"] > ap.DURATION + 0.05
    if long_clip:
        max_start = max(0.0, len(clip["y"]) / ap.SAMPLE_RATE - ap.DURATION)
        st.session_state["win_start"] = st.slider(
            "Start of the 5-second window to classify (s)", 0.0, float(max_start),
            float(min(st.session_state.get("win_start", 0.0), max_start)), 0.5)
    clip, window = current_window()

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(stat("Duration", f"{clip['duration']:.2f} s"), unsafe_allow_html=True)
    c2.markdown(stat("Original rate", f"{clip['orig_sr']:,} Hz" if clip["orig_sr"] else "n/a"),
                unsafe_allow_html=True)
    c3.markdown(stat("Processed rate", f"{ap.SAMPLE_RATE:,} Hz"), unsafe_allow_html=True)
    c4.markdown(stat("Analysed", f"{min(ap.DURATION, len(window) / ap.SAMPLE_RATE):.1f} s"),
                unsafe_allow_html=True)
    st.write("")

    if np.max(np.abs(window)) < 1e-4:
        st.warning("This clip is silent. The prediction below is not meaningful.")

    out = model.predict_waveform(window, threshold)

    left, right = st.columns([5, 7])
    with left:
        if out["is_unknown"]:
            st.markdown(f"""<div class="result unknown"><div class="eyebrow">Result</div>
                <div class="name">Unknown sound</div>
                <div class="conf">Top probability {pct(out['confidence'])} is below the {pct(threshold)} threshold</div>
                <p class="note" style="margin-top:.5rem">Closest class: {out['label']}. The model only knows
                10 sounds, so this may be something else.</p></div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="result"><div class="eyebrow">Predicted sound</div>
                <div class="name">{out['label']}</div>
                <div class="conf">{pct(out['confidence'])} confidence</div></div>""", unsafe_allow_html=True)
        st.markdown("##### Top 3 predictions")
        for i, (name, p) in enumerate(out["top3"]):
            st.markdown(f"""<div class="bar-row"><div class="bar-label"><span>{name}</span><span>{pct(p)}</span></div>
                <div class="bar-track"><div class="bar-fill {'first' if i == 0 else ''}" style="width:{100 * p:.1f}%"></div></div></div>""",
                        unsafe_allow_html=True)
    with right:
        st.markdown("##### Mel spectrogram fed to the CNN")
        st.pyplot(fig_mel(out["log_mel"]))
        plt.close("all")

    if long_clip:
        with st.expander("Analyse the whole recording (sliding 5 s windows)"):
            if st.button("Run timeline analysis"):
                rows = model.predict_timeline(clip["y"])
                st.pyplot(fig_timeline(rows, model.display_names))
                plt.close("all")
                st.dataframe(pd.DataFrame([{"Start (s)": round(r["start"], 1), "End (s)": round(r["end"], 1),
                                            "Prediction": r["label"], "Confidence": pct(r["confidence"])}
                                           for r in rows]), hide_index=True)

    if clip["source"] == "sample":
        truth = clip["name"]
        meta = read_csv("esc10_metadata.csv")
        if meta is not None and (meta["filename"] == truth).any():
            true_cat = meta.loc[meta["filename"] == truth, "category"].iloc[0]
            ok = ap.display_name(true_cat) == out["label"]
            st.caption(f"True label of this test clip: **{ap.display_name(true_cat)}** "
                       f"({'correct' if ok else 'incorrect'} prediction)")


# ================================================================== VISUALIZATION
def page_visualization():
    st.title("Audio visualization")
    clip, window = current_window()
    if clip is None:
        need_clip()
        return
    st.markdown(f"**{clip['name']}**")
    st.markdown("##### Waveform")
    win = None
    if clip["duration"] > ap.DURATION + 0.05:
        s = st.session_state.get("win_start", 0.0)
        win = (s, s + ap.DURATION)
    st.pyplot(fig_waveform(clip["y"], win))
    plt.close("all")
    st.markdown("##### Mel spectrogram (128 bands, dB)")
    st.pyplot(fig_mel(ap.waveform_to_logmel(window)))
    plt.close("all")
    if st.toggle("Show log-frequency spectrogram (linear STFT bins on a log axis)"):
        st.pyplot(fig_logfreq(window))
        plt.close("all")
        st.caption("A plain STFT drawn with a logarithmic frequency axis, for comparison with the Mel view.")

    with st.expander("What does each preprocessing step do?"):
        st.table(pd.DataFrame({
            "Step": ["Load, mono, 22,050 Hz", "Fix length to 5 s", "Peak normalization",
                     "Mel spectrogram", "Power to dB", "Standardization"],
            "Why it is needed": [
                "One consistent signal format for every file type and microphone.",
                "The CNN needs an input of constant size.",
                "Volume of the recording should not decide the class.",
                "Converts sound into an image; Mel scale mimics human hearing.",
                "Energy spans a huge range; logarithm compresses it so quiet and loud details both show.",
                "Mean/std from the training set only; same file is used here in the app."],
        }))


# ================================================================== EXPLAINABILITY
def page_explain():
    st.title("Explainability (Grad-CAM)")
    if model is None:
        st.error(model_error)
        return
    clip, window = current_window()
    if clip is None:
        need_clip()
        return
    out = model.predict_waveform(window, threshold)
    choice = st.selectbox("Explain which class?", model.display_names, index=out["class_index"])
    cam, cls = model.grad_cam(window, model.display_names.index(choice))
    st.pyplot(fig_cam(out["log_mel"], cam, f"Grad-CAM for '{choice}'"))
    plt.close("all")
    st.markdown(
        "Bright regions are time-frequency areas that increased the score of the selected class. "
        "For example, a bark should highlight its short bursts, while steady rain spreads across time.")
    st.caption("Grad-CAM is an approximate explanation of the model's evidence, not proof of what it "
               "'understands'. The map comes from a coarse internal feature map and is resized to the spectrogram.")


# ================================================================== MODEL PERFORMANCE
def page_performance():
    st.title("Model performance")
    metrics = read_json("metrics.json")
    if metrics is None:
        st.warning("`results/metrics.json` not found. Train the model with "
                   "`notebooks/model_training.ipynb` and copy the `results/` folder here.")
        return
    c = st.columns(4)
    c[0].markdown(stat("Training acc.", pct(metrics["train_accuracy"])), unsafe_allow_html=True)
    c[1].markdown(stat("Validation acc.", pct(metrics["val_accuracy"])), unsafe_allow_html=True)
    c[2].markdown(stat("Test acc.", pct(metrics["test_accuracy"])), unsafe_allow_html=True)
    c[3].markdown(stat("Macro F1 (test)", f"{metrics['macro']['f1']:.3f}"), unsafe_allow_html=True)
    st.caption(f"Best epoch {metrics['best_epoch']} of {metrics['epochs_run']} | "
               f"{metrics['parameters']:,} parameters | test set: {metrics['n_test']} clips (one clip = "
               f"{100 / metrics['n_test']:.2f} percentage points).")
    st.write("")

    t1, t2, t3, t4, t5, t6 = st.tabs(["Training curves", "Confusion matrix", "Classification report",
                                      "CNN vs SVM", "Noise robustness", "Errors"])
    with t1:
        a, b = st.columns(2)
        with a:
            show_image("accuracy.png")
        with b:
            show_image("loss.png")
        st.markdown(f"Final losses - training: **{metrics['train_loss']:.3f}**, validation: "
                    f"**{metrics['val_loss']:.3f}**, test: **{metrics['test_loss']:.3f}**. "
                    "The training curve is computed on augmented clips with dropout active, so it is not "
                    "directly comparable with the clean accuracies above.")
    with t2:
        show_image("confusion_matrix.png")
    with t3:
        df = pd.DataFrame(metrics["per_class"])
        df.columns = ["Class", "Precision", "Recall", "F1-score", "Support"]
        st.dataframe(df.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}),
                     hide_index=True, width="stretch")
        st.markdown(f"**Macro average** - precision {metrics['macro']['precision']:.3f}, recall "
                    f"{metrics['macro']['recall']:.3f}, F1 {metrics['macro']['f1']:.3f}  \n"
                    f"**Weighted average** - precision {metrics['weighted']['precision']:.3f}, recall "
                    f"{metrics['weighted']['recall']:.3f}, F1 {metrics['weighted']['f1']:.3f}")
        txt = read_text("classification_report.txt")
        if txt:
            with st.expander("Full text report"):
                st.code(txt)
        with st.expander("What do these metrics mean?"):
            st.markdown(
                "- **Precision**: of the clips predicted as a class, the fraction that really were that class.\n"
                "- **Recall**: of the clips that truly belong to a class, the fraction the model found.\n"
                "- **F1-score**: harmonic mean of precision and recall.\n"
                "- **Accuracy**: fraction of all clips classified correctly.\n"
                "- **Macro average**: plain mean over classes; **weighted**: mean weighted by class size.")
    with t4:
        comp = read_csv("baseline_comparison.csv")
        if comp is None:
            st.info("`results/baseline_comparison.csv` not found.")
        else:
            st.dataframe(comp.style.format({c: "{:.3f}" for c in comp.columns[1:]}),
                         hide_index=True, width="stretch")
            st.caption("Both models use the same folds. The SVM uses mean/std of 40 MFCCs per clip.")
    with t5:
        show_image("noise_robustness.png")
        nd = read_csv("noise_robustness.csv")
        if nd is not None:
            st.dataframe(nd.style.format({"CNN accuracy": "{:.3f}", "SVM accuracy": "{:.3f}"}),
                         hide_index=True, width="stretch")
        st.caption("White Gaussian noise added to the test clips; lower SNR means louder noise.")
    with t6:
        show_image("misclassified.png")
        pred = read_csv("test_predictions.csv")
        if pred is not None:
            wrong = pred[~pred["correct"]]
            st.markdown(f"**{len(wrong)}** of {len(pred)} test clips were misclassified.")
            if len(wrong):
                st.dataframe(wrong, hide_index=True, width="stretch")

    st.markdown("---")
    st.subheader("Limitations")
    st.markdown(
        "- Only 240 original training clips: the model can overfit; augmentation and dropout reduce but "
        "do not remove this.\n"
        "- The test set has 80 clips, so the accuracy estimate is uncertain by several percentage points.\n"
        "- Results come from one fixed fold split, not the 5-fold average of the ESC protocol.\n"
        "- A softmax classifier is closed-set: it can only name one of the 10 learned sounds.")


# ================================================================== DATASET INFO
def page_dataset():
    st.title("Dataset information")
    st.markdown(
        "**ESC-50** (Piczak, 2015) contains 2,000 five-second environmental recordings in 50 classes "
        "(40 clips each) from Freesound, split into 5 official folds. This project uses the **ESC-10** "
        "subset: 10 classes, 400 clips. Source: github.com/karolpiczak/ESC-50")
    meta = read_csv("esc10_metadata.csv")
    if meta is None:
        st.warning("`results/esc10_metadata.csv` not found. Run the first cells of the training notebook.")
        return
    meta["Class"] = meta["category"].map(ap.display_name)
    counts = meta["Class"].value_counts().sort_index()

    c = st.columns(4)
    c[0].markdown(stat("Recordings", f"{len(meta)}"), unsafe_allow_html=True)
    c[1].markdown(stat("Classes", f"{meta['category'].nunique()}"), unsafe_allow_html=True)
    c[2].markdown(stat("Clip length", "5 s"), unsafe_allow_html=True)
    c[3].markdown(stat("Folds", f"{meta['fold'].nunique()}"), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([6, 5])
    with left:
        st.markdown("##### Class distribution")
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.bar(counts.index, counts.values, color=TEAL)
        ax.set_ylabel("Recordings")
        ax.set_ylim(0, counts.max() * 1.2)
        for i, v in enumerate(counts.values):
            ax.text(i, v + 0.8, str(v), ha="center", fontsize=9)
        plt.xticks(rotation=35, ha="right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close("all")
    with right:
        st.markdown("##### Dataset split (official folds)")
        split = pd.DataFrame({
            "Split": ["Training", "Validation", "Test"],
            "Folds": ["1, 2, 3", "4", "5"],
            "Recordings": [int(meta["fold"].isin([1, 2, 3]).sum()), int((meta["fold"] == 4).sum()),
                           int((meta["fold"] == 5).sum())],
        })
        st.dataframe(split, hide_index=True, width="stretch")
        st.markdown('<p class="note">Folds group clips cut from the same original recording, so no recording '
                    'appears in two splits (no leakage). Augmentation is applied to training clips only.</p>',
                    unsafe_allow_html=True)

    st.markdown("##### Recordings per class and fold")
    st.dataframe(pd.crosstab(meta["Class"], meta["fold"]), width="stretch")
    st.markdown("##### One example spectrogram per class")
    show_image("sample_spectrograms.png")


PAGES = {"Home": page_home, "Classify": page_classify, "Visualization": page_visualization,
         "Explainability": page_explain, "Model Performance": page_performance,
         "Dataset Info": page_dataset}
PAGES[page]()

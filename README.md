# 🛡️ AudioShield — Deepfake Audio Detector

A sleek, dark-mode Streamlit web app that detects AI-generated (deepfake) audio using a Wav2Vec2 acoustic fingerprint model.

![AudioShield UI](https://img.shields.io/badge/UI-Redesigned-6B6BFF?style=for-the-badge) ![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

---

## ✨ Features

- **Dark-mode UI** — deep navy/black design with purple accents
- **Confidence meter** — animated progress bar showing model certainty
- **Waveform visualisation** — colour-coded by verdict (green = genuine, red = deepfake)
- **Mel spectrogram** — inferno colourmap spectral analysis
- **3-metric panel** — P(deepfake), Duration, Sample Rate at a glance
- **Supports WAV, FLAC, MP3**

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/<your-username>/deepfake-audio-detection.git
cd deepfake-audio-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (required before running the app)
python train_w2v.py

# 4. Launch
python -m streamlit run app.py
```

---

## 🏗️ Project Structure

```
├── app.py               ← Streamlit UI (redesigned)
├── predict.py           ← Inference helper
├── train_w2v.py         ← Wav2Vec2 feature-based training
├── train_cnn.py         ← CNN spectrogram training
├── train.py             ← General training entry point
├── prepare_wav2vec.py   ← Pre-compute Wav2Vec2 embeddings
├── prepare_cache.py     ← Cache audio features
├── src/
│   ├── audio_features.py
│   ├── cnn.py
│   ├── data.py
│   ├── metrics.py
│   ├── spectrogram.py
│   └── wav2vec_features.py
├── models/              ← Saved model artefacts (after training)
└── requirements.txt
```

---

## 🧠 How It Works

| Step | What happens |
|------|-------------|
| **1. Upload** | Drop a `.wav`, `.flac`, or `.mp3` clip |
| **2. Embed** | Wav2Vec2 converts the raw waveform into acoustic embeddings |
| **3. Classify** | A trained classifier checks for vocoder & TTS artifacts |
| **4. Result** | `GENUINE` or `DEEPFAKE` verdict with confidence score |

---

## 📦 Requirements

See `requirements.txt`. Key packages:

- `streamlit >= 1.30`
- `librosa >= 0.10`
- `torch >= 2.1`
- `scikit-learn >= 1.3`
- `joblib >= 1.3`

For GPU acceleration, install the CUDA-enabled PyTorch build first:  
👉 https://pytorch.org/get-started/locally/

---

## 🎨 UI Redesign

The original app used a coloured full-page background. The new design features:

- **Palette:** `#0D0D14` base · `#6B6BFF` indigo accent · `#00D97E` genuine green · `#FF4B4B` deepfake red
- **Typography:** Inter (UI) + JetBrains Mono (data values)
- **Layout:** Centred single-column, 900 px max-width
- **Components:** Verdict card with glow effect · animated confidence bar · metric grid

---

## 📄 License

MIT

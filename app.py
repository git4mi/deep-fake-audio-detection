#!/usr/bin/env python
"""
app.py - Deepfake Audio Detection (Streamlit) — Redesigned UI
Run:  python -m streamlit run app.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(
    page_title="AudioShield — Deepfake Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---- model guard ----
if not (ROOT / "models" / "meta.json").exists():
    st.error("⚠️  No trained model found. Run `python train_w2v.py` first, then reload.")
    st.stop()
from predict import predict_file  # noqa: E402


def render_waveform_fig(y, sr, accent_hex):
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 2.2))
    fig.patch.set_facecolor("#0D0D14")
    ax.set_facecolor("#0D0D14")
    t = np.arange(len(y)) / sr
    ax.fill_between(t, y, -y, color=accent_hex, alpha=0.18)
    ax.plot(t, y, color=accent_hex, linewidth=0.7, alpha=0.9)
    ax.set_xlim(0, t[-1] if len(t) else 1)
    ax.set_ylim(-1.05, 1.05)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout(pad=0)
    return fig


def render_spectrogram_fig(y, sr):
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 2.8))
    fig.patch.set_facecolor("#0D0D14")
    ax.set_facecolor("#0D0D14")
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    Sdb = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(Sdb, sr=sr, x_axis="time", y_axis="mel",
                             fmax=8000, ax=ax, cmap="inferno")
    ax.set_title("")
    ax.tick_params(colors="#6B7280", labelsize=7)
    ax.xaxis.label.set_color("#6B7280")
    ax.yaxis.label.set_color("#6B7280")
    fig.tight_layout(pad=0)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── reset ── */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif !important;
    background: #0D0D14 !important;
    color: #E8E8F0 !important;
}
.block-container {
    max-width: 900px !important;
    padding: 3rem 2rem 4rem 2rem !important;
    margin: 0 auto;
}
footer, #MainMenu, header { visibility: hidden; }

/* ── hide default streamlit uploader label ── */
[data-testid="stFileUploaderDropzoneInstructions"] p { display: none; }

/* ── typography helpers ── */
.eyebrow {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #6B6BFF;
    margin-bottom: 0.55rem;
}
.hero-title {
    font-size: 3.4rem;
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -1.5px;
    color: #FFFFFF;
    margin: 0 0 1rem 0;
}
.hero-title span { color: #6B6BFF; }
.hero-sub {
    font-size: 1rem;
    color: #8888A8;
    max-width: 42ch;
    line-height: 1.65;
    margin: 0 0 2.5rem 0;
}

/* ── upload zone ── */
.upload-label {
    font-size: 0.78rem;
    font-weight: 500;
    color: #6B6BFF;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
[data-testid="stFileUploaderDropzone"] {
    background: #13131F !important;
    border: 1.5px dashed #2D2D4A !important;
    border-radius: 12px !important;
    padding: 1.6rem !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #6B6BFF !important;
}
.stApp [data-testid="stFileUploaderDropzone"] svg { color: #6B6BFF; }

/* ── verdict card ── */
.verdict-card {
    border-radius: 16px;
    padding: 2rem 2.2rem;
    margin: 1.8rem 0;
    position: relative;
    overflow: hidden;
}
.verdict-card.genuine {
    background: linear-gradient(135deg, #0B1F17 0%, #0E2B20 100%);
    border: 1px solid #1A4A31;
}
.verdict-card.fake {
    background: linear-gradient(135deg, #1F0B0B 0%, #2B0E0E 100%);
    border: 1px solid #4A1A1A;
}
.verdict-card .glow {
    position: absolute; top: -60px; right: -60px;
    width: 200px; height: 200px; border-radius: 50%;
    filter: blur(60px); opacity: 0.35; pointer-events: none;
}
.verdict-card.genuine .glow { background: #00D97E; }
.verdict-card.fake    .glow { background: #FF4B4B; }

.verdict-badge {
    display: inline-flex; align-items: center; gap: 0.5rem;
    padding: 0.3rem 0.85rem; border-radius: 20px;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.12em;
    text-transform: uppercase; margin-bottom: 1rem;
}
.verdict-badge.genuine { background: #00D97E22; color: #00D97E; border: 1px solid #00D97E44; }
.verdict-badge.fake    { background: #FF4B4B22; color: #FF4B4B; border: 1px solid #FF4B4B44; }

.verdict-label {
    font-size: 2.6rem;
    font-weight: 700;
    letter-spacing: -1px;
    line-height: 1;
    margin-bottom: 0.3rem;
}
.verdict-label.genuine { color: #00D97E; }
.verdict-label.fake    { color: #FF4B4B; }

.verdict-desc { font-size: 0.92rem; color: #8888A8; margin-bottom: 1.6rem; }

.metric-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.9rem;
}
.metric-cell {
    background: #0D0D14;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    border: 1px solid #1E1E30;
}
.metric-cell .mk { font-size: 0.68rem; font-weight: 500; color: #5A5A7A;
                   letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 0.3rem; }
.metric-cell .mv { font-family: 'JetBrains Mono', monospace; font-size: 1.1rem;
                   font-weight: 500; color: #E8E8F0; }

/* ── confidence bar ── */
.conf-bar-wrap { margin: 1.6rem 0 0.5rem; }
.conf-bar-label { display:flex; justify-content:space-between; align-items:center;
                  font-size:0.75rem; color:#5A5A7A; margin-bottom:0.4rem; }
.conf-bar-track { background:#1E1E30; border-radius:99px; height:6px; overflow:hidden; }
.conf-bar-fill  { height:6px; border-radius:99px; transition: width .5s ease; }

/* ── panel headers ── */
.panel-header {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.12em;
    text-transform: uppercase; color: #4A4A6A; margin: 1.8rem 0 0.6rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.panel-header::after {
    content: ''; flex: 1; height: 1px; background: #1E1E30;
}

/* ── audio player override ── */
.stAudio { margin: 0.8rem 0; }
audio { border-radius: 8px !important; width: 100% !important; }

/* ── idle state hint ── */
.idle-hint {
    text-align: center;
    color: #2D2D4A;
    font-size: 0.88rem;
    padding: 3rem 0 1rem;
    letter-spacing: 0.02em;
}

/* ── divider ── */
.divider { border: none; border-top: 1px solid #1A1A28; margin: 2rem 0; }

/* ── how it works ── */
.how-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.2rem; margin-top: 1rem; }
.how-cell { background: #13131F; border: 1px solid #1E1E30; border-radius: 12px; padding: 1.2rem 1.2rem 1.1rem; }
.how-num  { font-size: 0.65rem; font-weight: 700; letter-spacing: 0.15em; color: #6B6BFF;
            text-transform: uppercase; margin-bottom: 0.5rem; }
.how-title{ font-size: 0.88rem; font-weight: 600; color: #C8C8E0; margin-bottom: 0.3rem; }
.how-body { font-size: 0.78rem; color: #5A5A7A; line-height: 1.55; }

/* ── file uploader label ── */
.stApp label[data-testid="stWidgetLabel"] { display: none !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="eyebrow">🛡️ AudioShield</div>', unsafe_allow_html=True)
st.markdown(
    '<h1 class="hero-title">Is that voice <span>real?</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-sub">Upload any speech clip and AudioShield will analyse its acoustic '
    'fingerprint using a Wav2Vec2 model to determine if the voice is human or AI-generated.</p>',
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# UPLOAD
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="upload-label">Drop audio here</div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "upload",
    type=["wav", "flac", "mp3"],
    label_visibility="collapsed",
    help="Supported formats: WAV, FLAC, MP3",
)

result, is_fake, y, sr = None, False, None, None

if uploaded is not None:
    suffix = Path(uploaded.name).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name

    with st.spinner("Analysing acoustic fingerprint…"):
        result = predict_file(tmp_path)
        import librosa
        y, sr = librosa.load(tmp_path, sr=16000, mono=True)

    is_fake = result["label"].startswith("Deepfake")


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────────────────────────────────────────
if result is not None:
    verdict      = "DEEPFAKE" if is_fake else "GENUINE"
    card_cls     = "fake" if is_fake else "genuine"
    badge_icon   = "⚠️" if is_fake else "✅"
    badge_text   = "AI-Generated" if is_fake else "Human Voice"
    desc_text    = ("This audio shows strong signs of AI synthesis. Treat it with caution."
                    if is_fake else
                    "This audio matches patterns consistent with a genuine human voice.")
    accent_hex   = "#FF4B4B" if is_fake else "#00D97E"
    conf_pct     = result["confidence"] * 100
    dur          = (len(y) / sr) if sr else 0.0

    st.markdown('<div class="panel-header">Result</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="verdict-card {card_cls}">
      <div class="glow"></div>
      <div class="verdict-badge {card_cls}">{badge_icon} {badge_text}</div>
      <div class="verdict-label {card_cls}">{verdict}</div>
      <div class="verdict-desc">{desc_text}</div>

      <div class="conf-bar-wrap">
        <div class="conf-bar-label">
          <span>Model confidence</span>
          <span style="font-family:'JetBrains Mono',monospace;color:#E8E8F0">{conf_pct:.1f}%</span>
        </div>
        <div class="conf-bar-track">
          <div class="conf-bar-fill"
               style="width:{conf_pct:.1f}%;background:{accent_hex};"></div>
        </div>
      </div>

      <div class="metric-grid">
        <div class="metric-cell">
          <div class="mk">P(deepfake)</div>
          <div class="mv">{result['prob_deepfake']:.4f}</div>
        </div>
        <div class="metric-cell">
          <div class="mk">Duration</div>
          <div class="mv">{dur:.2f}s</div>
        </div>
        <div class="metric-cell">
          <div class="mk">Sample rate</div>
          <div class="mv">{sr} Hz</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── audio player ──
    st.markdown('<div class="panel-header">Playback</div>', unsafe_allow_html=True)
    st.audio(uploaded)

    # ── waveform ──
    st.markdown('<div class="panel-header">Waveform</div>', unsafe_allow_html=True)
    st.pyplot(render_waveform_fig(y, sr, accent_hex), use_container_width=True)

    # ── spectrogram ──
    st.markdown('<div class="panel-header">Mel Spectrogram</div>', unsafe_allow_html=True)
    st.pyplot(render_spectrogram_fig(y, sr), use_container_width=True)

else:
    st.markdown(
        '<div class="idle-hint">Upload a clip above to see the analysis</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# HOW IT WORKS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown('<div class="panel-header">How it works</div>', unsafe_allow_html=True)
st.markdown("""
<div class="how-grid">
  <div class="how-cell">
    <div class="how-num">Step 01</div>
    <div class="how-title">Feature extraction</div>
    <div class="how-body">Your audio is passed through Facebook's Wav2Vec2 model, which converts raw waveforms into rich acoustic embeddings.</div>
  </div>
  <div class="how-cell">
    <div class="how-num">Step 02</div>
    <div class="how-title">Fingerprint matching</div>
    <div class="how-body">A trained classifier scans the embedding for telltale artifacts left by vocoders and neural TTS systems.</div>
  </div>
  <div class="how-cell">
    <div class="how-num">Step 03</div>
    <div class="how-title">Verdict</div>
    <div class="how-body">A probability score is returned. Clips above the threshold are flagged as AI-generated; the rest are marked genuine.</div>
  </div>
</div>
""", unsafe_allow_html=True)

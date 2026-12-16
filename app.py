import io
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from advice import best_wake_time, recommendations, sleep_period, sleep_stats
from model_def import build_model
from signal_utils import CHANNEL, STAGES, edf_channels, load_night, signal_from_array, smooth_probs

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model" / "sleepsens.keras"
DEMO_PATH = BASE / "model" / "demo_night.npz"

COLORS = {"Wake": "#f2c14e", "N1": "#f4a988", "N2": "#c08fc9", "N3": "#7d6fd1", "REM": "#e5707e"}
STAGE_TEXT = {
    "Wake": "Awake. Eyes open or just closed, the mind still alert.",
    "N1": "Light sleep. Drifting off, easy to wake up.",
    "N2": "Steady light sleep. The heart slows and the brain makes short bursts called sleep spindles.",
    "N3": "Deep sleep. Slow waves take over and the body repairs itself.",
    "REM": "Dream sleep. The eyes dart beneath closed lids while the muscles rest.",
}

st.set_page_config(page_title="Somnia", layout="wide", initial_sidebar_state="collapsed")


# ====================== look and animation ======================
def star_shadows(count, seed):
    rng = np.random.default_rng(seed)
    return ", ".join(
        f"{rng.uniform(0, 100):.1f}vw {rng.uniform(0, 100):.1f}vh rgba(255,244,230,{rng.uniform(.5, 1):.2f})"
        for _ in range(count)
    )


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Gloock&family=Montserrat:wght@300;400;600&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Montserrat', sans-serif; }
.stApp {
    color: #f6e7d8;
    background:
        radial-gradient(1100px 600px at 85% 0%, rgba(233,165,107,.30), transparent 60%),
        radial-gradient(900px 700px at 5% 100%, rgba(140,80,130,.40), transparent 60%),
        linear-gradient(180deg, #17101f, #231629 55%, #2d1b2f);
}
h1, h2, h3, h4, p, label, span, li, div { color: #f6e7d8; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
div.block-container { position: relative; z-index: 2; max-width: 1080px; padding-top: 2.5rem; }

/* ---------- animated night sky ---------- */
.sky { position: fixed; inset: 0; pointer-events: none; z-index: 1; overflow: hidden; }
.star { position: absolute; top: 0; left: 0; border-radius: 50%; background: transparent; }
.s1 { width: 1px; height: 1px; box-shadow: __S1__; animation: twinkle 4s ease-in-out infinite; }
.s2 { width: 2px; height: 2px; box-shadow: __S2__; animation: twinkle 6s ease-in-out 1.2s infinite; }
.s3 { width: 3px; height: 3px; box-shadow: __S3__; animation: twinkle 9s ease-in-out 2.4s infinite; }
@keyframes twinkle { 0%, 100% { opacity: .25; } 50% { opacity: 1; } }

.moon { position: absolute; top: 9vh; right: 9vw; width: 92px; height: 92px; border-radius: 50%;
    box-shadow: inset -24px 8px 0 0 #f6e7d8, 0 0 70px rgba(246,231,216,.28); animation: bob 10s ease-in-out infinite; }
@keyframes bob { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(14px); } }

.shoot { position: absolute; top: 14vh; left: 72vw; width: 130px; height: 2px; opacity: 0;
    background: linear-gradient(90deg, rgba(255,255,255,0), #fff); animation: shoot 15s linear 3s infinite; }
@keyframes shoot {
    0% { opacity: 0; transform: translate(0, 0) rotate(145deg); }
    2% { opacity: 1; }
    7% { opacity: 0; transform: translate(-420px, 300px) rotate(145deg); }
    100% { opacity: 0; transform: translate(-420px, 300px) rotate(145deg); }
}
.cloud { position: absolute; left: -40%; width: 300px; height: 70px; border-radius: 50%;
    background: rgba(255,255,255,.07); filter: blur(22px); animation: drift 90s linear infinite; }
.c1 { top: 22vh; } .c2 { top: 58vh; animation-duration: 130s; animation-delay: -50s; width: 380px; }
@keyframes drift { from { left: -40%; } to { left: 115%; } }

/* ---------- type ---------- */
.wordmark { font-family: 'Gloock', serif; font-size: 40px; color: #fff; margin: 0; animation: fade 1s ease both; }
.kicker { letter-spacing: 5px; font-size: 11px; opacity: .75; margin-bottom: 18px; }
.rule { height: 1px; background: linear-gradient(90deg, rgba(246,231,216,.5), transparent); margin: 34px 0 20px 0; }
.heading { font-family: 'Gloock', serif; font-size: 26px; color: #fff; margin-bottom: 4px; }
.hint { font-size: 13px; opacity: .7; margin-bottom: 14px; }
@keyframes fade { from { opacity: 0; } to { opacity: 1; } }

/* ---------- buttons ---------- */
.stButton button {
    background: rgba(255,255,255,.92); color: #4c1818 !important; border: none; border-radius: 100px;
    font-weight: 600; letter-spacing: 3px; padding: 12px 28px; animation: glow 3.5s ease-in-out infinite;
}
.stButton button p { color: #4c1818 !important; }
.stButton button:hover { background: #fff; }
@keyframes glow { 0%, 100% { box-shadow: 0 0 0 0 rgba(246,231,216,.0); } 50% { box-shadow: 0 0 34px 4px rgba(246,231,216,.35); } }

/* ---------- "choose a night" cards (works on new and older Streamlit) ---------- */
[data-testid="stRadioGroup"], div[role="radiogroup"] { gap: 18px !important; flex-wrap: wrap; }
[data-testid="stRadioOption"], label[data-baseweb="radio"] {
    background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.18); border-radius: 22px;
    padding: 26px 40px !important; min-width: 280px; cursor: pointer; transition: all .3s ease; margin: 0 !important;
}
[data-testid="stRadioOption"]:hover, label[data-baseweb="radio"]:hover { background: rgba(255,255,255,.11); transform: translateY(-3px); }
[data-testid="stRadioOption"] > div > div:first-child { display: none !important; }
label[data-baseweb="radio"] > div:first-child { display: none !important; }
[data-testid="stRadioOption"] p, label[data-baseweb="radio"] p { font-family: 'Gloock', serif; font-size: 22px; color: #fff; }
[data-testid="stRadioOption"][data-selected="true"], label[data-baseweb="radio"]:has(input:checked) {
    background: rgba(242,193,78,.14); border-color: #f2c14e; box-shadow: 0 0 36px rgba(242,193,78,.22);
}

/* ---------- slider ---------- */
[data-testid="stSliderThumbValue"], [data-testid="stThumbValue"], [data-testid="stSliderTickBar"] { display: none !important; }

/* ---------- night ribbon ---------- */
.ribbon-wrap { position: relative; padding-top: 16px; }
.ribbon { display: flex; height: 16px; border-radius: 10px; overflow: hidden; opacity: .95; }
.ribbon span { display: block; height: 100%; }
.marker { position: absolute; top: 4px; width: 3px; height: 38px; border-radius: 3px; background: #fff;
    box-shadow: 0 0 14px 3px rgba(255,255,255,.7); transition: left .3s ease; }
.legend { display: flex; gap: 22px; flex-wrap: wrap; margin-top: 12px; font-size: 12px; letter-spacing: 2px; opacity: .85; }
.legend i { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; }

/* ---------- stage scenes ---------- */
.scene { position: relative; height: 320px; border-radius: 30px; overflow: hidden; animation: fade .9s ease both;
    border: 1px solid rgba(255,255,255,.14); }
.scene .label { position: absolute; left: 28px; bottom: 22px; z-index: 5; }
.scene .label b { font-family: 'Gloock', serif; font-weight: 400; font-size: 44px; color: #fff; display: block; line-height: 1; }
.scene .label small { letter-spacing: 3px; font-size: 11px; opacity: .85; }

.sc-wake { background: linear-gradient(180deg, #7a4a6b 0%, #e59a62 75%, #f6c177 100%); }
.sun { position: absolute; left: 50%; bottom: -70px; width: 190px; height: 190px; margin-left: -95px; border-radius: 50%;
    background: radial-gradient(circle, #fff3c4 0%, #f6c177 55%, rgba(246,193,119,0) 72%); animation: breathe 6s ease-in-out infinite; }
.rays { position: absolute; left: 50%; bottom: -260px; width: 520px; height: 520px; margin-left: -260px; border-radius: 50%;
    background: repeating-conic-gradient(rgba(255,243,196,.20) 0 6deg, transparent 6deg 18deg); animation: spin 70s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes breathe { 0%, 100% { transform: scale(1); } 50% { transform: scale(1.08); } }

.sc-n1 { background: linear-gradient(180deg, #3d2b4f 0%, #8f6a9c 100%); }
.sc-n1 .cloud { background: rgba(255,255,255,.26); filter: blur(10px); height: 56px; width: 220px; }
.sc-n1 .a { top: 22%; animation-duration: 38s; } .sc-n1 .b { top: 44%; animation-duration: 55s; animation-delay: -20s; width: 280px; }
.sc-n1 .c { top: 64%; animation-duration: 46s; animation-delay: -9s; }

.sc-n2 { background: linear-gradient(180deg, #2a1f4a 0%, #5b4a8b 100%); }
.wave { position: absolute; left: 0; width: 200%; height: 90px; bottom: 0; opacity: .55; animation: slide 16s linear infinite; }
.wave.w2 { bottom: 24px; opacity: .35; animation-duration: 24s; } .wave.w3 { bottom: 52px; opacity: .22; animation-duration: 34s; }
@keyframes slide { to { transform: translateX(-50%); } }
.sc-n2 .tiny-moon { position: absolute; top: 28px; right: 36px; width: 44px; height: 44px; border-radius: 50%;
    box-shadow: inset -11px 4px 0 0 #f6e7d8; animation: bob 8s ease-in-out infinite; }

.sc-n3 { background: radial-gradient(circle at 50% 45%, #2b2a6b 0%, #0d0b24 75%); }
.orb { position: absolute; left: 50%; top: 42%; width: 130px; height: 130px; margin: -65px 0 0 -65px; border-radius: 50%;
    background: radial-gradient(circle, #a89bff 0%, #4a3fb0 60%, rgba(74,63,176,0) 75%); animation: deep 8s ease-in-out infinite; }
.ring { position: absolute; left: 50%; top: 42%; width: 130px; height: 130px; margin: -65px 0 0 -65px; border-radius: 50%;
    border: 1px solid rgba(168,155,255,.55); animation: ripple 9s ease-out infinite; }
.ring.r2 { animation-delay: 3s; } .ring.r3 { animation-delay: 6s; }
@keyframes deep { 0%, 100% { transform: scale(.92); opacity: .8; } 50% { transform: scale(1.12); opacity: 1; } }
@keyframes ripple { from { transform: scale(1); opacity: .8; } to { transform: scale(4.2); opacity: 0; } }

.sc-rem { background: linear-gradient(180deg, #1c1030 0%, #7a3b5e 100%); }
.eye { position: absolute; left: 50%; top: 40%; margin: -55px 0 0 -110px; }
.iris { animation: dart 3.2s steps(1, end) infinite; }
@keyframes dart { 0% { transform: translateX(-26px); } 14% { transform: translateX(22px); } 28% { transform: translateX(-12px); }
    46% { transform: translateX(28px); } 62% { transform: translateX(-24px); } 80% { transform: translateX(8px); } 100% { transform: translateX(-26px); } }
.bubble { position: absolute; bottom: -20px; border-radius: 50%; background: rgba(255,255,255,.16); animation: rise 11s ease-in infinite; }
@keyframes rise { to { transform: translateY(-380px); opacity: 0; } }

/* ---------- moment details ---------- */
.clock { display: inline-block; background: #120c18; border: 1px solid #3a2a40; border-radius: 14px; padding: 8px 22px;
    font-size: 40px; font-weight: 600; letter-spacing: 3px; color: #fff; }
.stage-desc { font-size: 15px; line-height: 1.6; margin: 16px 0 22px 0; opacity: .92; }
.prob { display: flex; align-items: center; gap: 12px; margin: 9px 0; font-size: 13px; letter-spacing: 2px; }
.prob .n { width: 46px; } .prob .v { width: 40px; text-align: right; opacity: .8; }
.pbar { flex: 1; height: 6px; border-radius: 6px; background: rgba(255,255,255,.10); overflow: hidden; }
.pbar i { display: block; height: 100%; border-radius: 6px; transition: width .6s ease; }
.foot { text-align: center; font-size: 11px; letter-spacing: 3px; opacity: .6; margin-top: 50px; }

/* ---------- tabs, report, alarm ---------- */
[data-testid="stTabs"] button p, button[data-baseweb="tab"] p { font-family: 'Gloock', serif; font-size: 20px; letter-spacing: 1px; }
.stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 28px 20px; margin: 24px 0 8px; }
.stat b { display: block; font-family: 'Gloock', serif; font-weight: 400; font-size: 34px; color: #fff; line-height: 1.1; }
.stat span { font-size: 11px; letter-spacing: 3px; text-transform: uppercase; opacity: .75; }
.tip { border-left: 3px solid #f2c14e; padding: 4px 0 4px 18px; margin: 18px 0; }
.tip b { font-family: 'Gloock', serif; font-weight: 400; font-size: 20px; color: #fff; display: block; margin-bottom: 4px; }
.tip p { margin: 0; font-size: 14px; line-height: 1.6; opacity: .92; }
.chips { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 14px; }
.chip { flex: 1 1 260px; border: 1px solid rgba(255,255,255,.18); border-radius: 18px; padding: 16px 20px; background: rgba(255,255,255,.05); }
.chip b { display: block; font-size: 15px; color: #fff; margin-bottom: 4px; }
.chip span { font-size: 13px; opacity: .85; line-height: 1.5; }
.fine { font-size: 12px; opacity: .6; margin-top: 28px; line-height: 1.7; }
</style>
"""


SKY = """
<div class="sky">
  <div class="star s1"></div><div class="star s2"></div><div class="star s3"></div>
  <div class="moon"></div><div class="shoot"></div>
  <div class="cloud c1"></div><div class="cloud c2"></div>
</div>
"""

st.markdown(
    CSS.replace("__S1__", star_shadows(70, 1)).replace("__S2__", star_shadows(40, 2)).replace("__S3__", star_shadows(18, 3)),
    unsafe_allow_html=True,
)
st.markdown(SKY, unsafe_allow_html=True)


# ====================== helpers ======================
@st.cache_resource
def get_model():
    try:
        return tf.keras.models.load_model(MODEL_PATH)
    except Exception:
        # The file was saved by a newer Keras than the one installed here:
        # rebuild the same network and load only the trained weights.
        model = build_model()
        model.load_weights(MODEL_PATH)
        return model


def predict(x):
    probs = get_model().predict(x, batch_size=128, verbose=0)
    return probs.argmax(axis=1), probs


def save_temp(data, suffix):
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    handle.write(data)
    handle.close()
    return handle.name


@st.cache_data(show_spinner=False)
def read_channels(edf_bytes):
    path = save_temp(edf_bytes, ".edf")
    try:
        return edf_channels(path)
    finally:
        Path(path).unlink(missing_ok=True)


@st.cache_data(show_spinner=False)
def read_edf(edf_bytes, channel):
    path = save_temp(edf_bytes, ".edf")
    try:
        return load_night(path, None, channel=channel)[0]
    finally:
        Path(path).unlink(missing_ok=True)


def _is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


@st.cache_data(show_spinner=False)
def read_csv_table(csv_bytes):
    """Read a CSV/TXT of numbers (with or without a header line) -> table of numeric columns."""
    text = csv_bytes.decode("utf-8", errors="ignore")
    first_line = text.splitlines()[0] if text.strip() else ""
    sep = "," if "," in first_line else (";" if ";" in first_line else ("\t" if "\t" in first_line else r"\s+"))
    tokens = [t for t in first_line.replace(";", ",").replace("\t", ",").replace(" ", ",").split(",") if t]
    has_header = not all(_is_number(t) for t in tokens)
    table = pd.read_csv(io.StringIO(text), sep=sep, header=0 if has_header else None)
    return table.select_dtypes("number")


def ribbon_html(pred, marker_pct):
    runs, start = [], 0
    for i in range(1, len(pred) + 1):
        if i == len(pred) or pred[i] != pred[start]:
            runs.append((int(pred[start]), i - start))
            start = i
    segments = "".join(f'<span style="flex:{n};background:{COLORS[STAGES[s]]}"></span>' for s, n in runs)
    legend = "".join(f'<span><i style="background:{COLORS[s]}"></i>{s.upper()}</span>' for s in STAGES)
    return (f'<div class="ribbon-wrap"><div class="ribbon">{segments}</div>'
            f'<div class="marker" style="left:{marker_pct:.2f}%"></div></div><div class="legend">{legend}</div>')


def scene_html(stage):
    """One animated scene per sleep stage."""
    label = f'<div class="label"><b>{stage}</b><small>{ {"Wake": "AWAKE", "N1": "LIGHT SLEEP", "N2": "LIGHT SLEEP", "N3": "DEEP SLEEP", "REM": "DREAM SLEEP"}[stage] }</small></div>'
    if stage == "Wake":
        inner = '<div class="rays"></div><div class="sun"></div>'
        return f'<div class="scene sc-wake">{inner}{label}</div>'
    if stage == "N1":
        inner = '<div class="cloud a"></div><div class="cloud b"></div><div class="cloud c"></div>'
        return f'<div class="scene sc-n1">{inner}{label}</div>'
    if stage == "N2":
        path = "M0 45 Q 100 5 200 45 T 400 45 T 600 45 T 800 45 V90 H0 Z"
        wave = f'<svg class="wave {{c}}" viewBox="0 0 800 90" preserveAspectRatio="none"><path d="{path}" fill="#c9b6f2"/></svg>'
        inner = '<div class="tiny-moon"></div>' + wave.format(c="w3") + wave.format(c="w2") + wave.format(c="w1")
        return f'<div class="scene sc-n2">{inner}{label}</div>'
    if stage == "N3":
        inner = '<div class="ring"></div><div class="ring r2"></div><div class="ring r3"></div><div class="orb"></div>'
        return f'<div class="scene sc-n3">{inner}{label}</div>'
    bubbles = "".join(
        f'<div class="bubble" style="left:{x}%;width:{w}px;height:{w}px;animation-delay:{d}s;animation-duration:{t}s"></div>'
        for x, w, d, t in [(12, 18, 0, 11), (28, 30, 3, 13), (46, 14, 6, 10), (63, 26, 1.5, 12), (80, 20, 4.5, 11), (90, 12, 8, 9)]
    )
    eye = ('<svg class="eye" width="220" height="110" viewBox="0 0 220 110">'
           '<path d="M6 55 Q110 -12 214 55 Q110 122 6 55 Z" fill="#f6e7d8"/>'
           '<g class="iris"><circle cx="110" cy="55" r="26" fill="#7a3b5e"/><circle cx="110" cy="55" r="11" fill="#1c1030"/>'
           '<circle cx="119" cy="46" r="5" fill="#fff" opacity=".85"/></g></svg>')
    return f'<div class="scene sc-rem">{bubbles}{eye}{label}</div>'


def prob_html(row):
    order = np.argsort(row)[::-1]
    return "".join(
        f'<div class="prob"><span class="n">{STAGES[i].upper()}</span>'
        f'<div class="pbar"><i style="width:{row[i] * 100:.0f}%;background:{COLORS[STAGES[i]]}"></i></div>'
        f'<span class="v">{row[i] * 100:.0f}%</span></div>'
        for i in order
    )


# ====================== page ======================
st.markdown('<div class="wordmark">Somnia</div><div class="kicker">SLEEP STAGE DETECTION FROM EEG</div>', unsafe_allow_html=True)



if not MODEL_PATH.exists():
    st.error("Model not found. Run `SleepSens_Training.ipynb` first - it creates the `model/` folder.")
    st.stop()

st.markdown('<div class="heading">Choose a night</div><div class="hint">Start with the demo, or bring a recording of your own.</div>',
            unsafe_allow_html=True)
source = st.radio("Night", ["Demo night", "Upload a recording"], horizontal=True, label_visibility="collapsed")

x = None
if source == "Demo night":
    if not DEMO_PATH.exists():
        st.error("Demo night not found. Run the training notebook to create it.")
        st.stop()
    x = np.load(DEMO_PATH)["x"]
else:
    st.markdown('<div class="hint" style="margin-top:18px">An EEG recording as an <b>.edf</b> file (you pick the channel), '
                'or a <b>.csv / .txt</b> with one column of EEG values. Works best with a frontal channel like Fpz-Cz.</div>',
                unsafe_allow_html=True)
    upload = st.file_uploader("Recording", type=["edf", "csv", "txt"], label_visibility="collapsed")
    if upload is None:
        st.stop()
    try:
        if upload.name.lower().endswith(".edf"):
            channels = read_channels(upload.getvalue())
            eeg_first = sorted(channels, key=lambda c: ("EEG" not in c.upper(), c != CHANNEL))
            channel = st.selectbox("EEG channel", eeg_first)
            with st.spinner("Reading the recording..."):
                x = read_edf(upload.getvalue(), channel)
        else:
            table = read_csv_table(upload.getvalue())
            if table.shape[1] == 0:
                st.error("No numeric column found in this file.")
                st.stop()
            c1, c2 = st.columns(2)
            column = c1.selectbox("Column with EEG values", list(table.columns))
            rate = c2.number_input("Sampling rate (Hz)", min_value=1.0, max_value=5000.0, value=100.0)
            with st.spinner("Preparing the signal..."):
                x = signal_from_array(table[column].to_numpy(), float(rate))
    except Exception as err:
        st.error(f"Could not read this recording: {err}")
        st.stop()

if x is None or len(x) == 0:
    st.error("No usable 30-second windows were found.")
    st.stop()

with st.spinner("Listening to the night..."):
    pred, probs = predict(x)

n = len(pred)
total_min = n * 0.5

toggle = getattr(st, "toggle", st.checkbox)
if toggle("Smooth the timeline", value=True,
          help="Averages each moment with its neighbours, so a single odd 30-second guess doesn't flicker."):
    probs = smooth_probs(probs)
    pred = probs.argmax(axis=1)

stats = sleep_stats(pred)
FRIENDLY = {"Wake": "awake", "N1": "light sleep (N1)", "N2": "light sleep (N2)", "N3": "deep sleep (N3)", "REM": "dream sleep (REM)"}


def clock(minutes):
    minutes = int(minutes)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def hm(minutes):
    return f"{int(minutes // 60)}h {int(minutes % 60):02d}m"


def details_html(minute, idx):
    stage = STAGES[pred[idx]]
    return (f'<div class="clock">{clock(minute)}</div><div class="hint" style="margin-top:6px">into the night</div>'
            f'<div class="stage-desc">{STAGE_TEXT[stage]}</div>'
            '<div class="hint">How sure the model is around this moment</div>' + prob_html(probs[idx]))


tab_night, tab_report, tab_alarm = st.tabs(["The night", "Sleep report", "Smart alarm"])

# ---------------------- tab 1: the night ----------------------
with tab_night:
    st.markdown('<div class="heading" style="margin-top:14px">The night at a glance</div>', unsafe_allow_html=True)
    ribbon_slot = st.empty()
    st.markdown('<div class="hint" style="margin-top:26px">Slide to any moment of the night, or press play</div>', unsafe_allow_html=True)
    skey = f"minute_{n}"
    if st.session_state.get("pending_pos") is not None:      # put the slider where playback was paused
        st.session_state[skey] = st.session_state.pop("pending_pos")

    def stop_play():
        st.session_state["playing"] = False

    def pause_play():
        st.session_state["playing"] = False
        st.session_state["pending_pos"] = st.session_state.get("pos")

    def start_play():
        st.session_state["playing"] = True

    minute = st.slider("Moment", 0, max(int(total_min) - 1, 1), 0, key=skey, label_visibility="collapsed", on_change=stop_play)
    playing = st.session_state.get("playing", False)
    b1, _ = st.columns([2, 3])
    with b1:
        if playing:
            st.button("PAUSE", on_click=pause_play)
        else:
            st.button("PLAY THE NIGHT", on_click=start_play)
    left, right = st.columns([3, 2], gap="large")
    scene_slot, detail_slot = left.empty(), right.empty()
    shown = {"stage": None}

    def show(minute_now):
        idx = min(int(minute_now * 2), n - 1)
        ribbon_slot.markdown(ribbon_html(pred, idx / max(n - 1, 1) * 100), unsafe_allow_html=True)
        if shown["stage"] != pred[idx]:          # only redraw the scene when the stage changes, so its animation keeps running
            scene_slot.markdown(scene_html(STAGES[pred[idx]]), unsafe_allow_html=True)
            shown["stage"] = pred[idx]
        detail_slot.markdown(details_html(minute_now, idx), unsafe_allow_html=True)

    show(minute)
    if playing:                                   # plays the sleeping part of the night, 2 minutes per step
        period = sleep_period(pred)
        last = min(int(total_min) - 1, int(period[1] * 0.5) + 10) if period else int(total_min) - 1
        first = minute if minute > 0 else (max(0, int(period[0] * 0.5) - 10) if period else 0)
        for m in range(first, last + 1, 2):
            st.session_state["pos"] = m
            show(m)
            time.sleep(0.7)
        st.session_state["playing"] = False
        st.session_state["pending_pos"] = last
        st.rerun()
    st.markdown('<div class="hint" style="margin-top:14px">Press pause or move the slider to stop the playback.</div>', unsafe_allow_html=True)

# ---------------------- tab 2: sleep report ----------------------
with tab_report:
    st.markdown('<div class="heading" style="margin-top:14px">Your night in numbers</div>'
                '<div class="hint">Estimated from the model\'s guesses. Times are counted from the start of the recording.</div>',
                unsafe_allow_html=True)
    if stats is None:
        st.info("No real stretch of sleep was found in this recording.")
    else:
        items = [
            (hm(stats["asleep"]), "Time asleep"), (f'{stats["efficiency"]:.0f}%', "Sleep efficiency"),
            (clock(stats["onset_min"]), "Fell asleep at"), (clock(stats["wake_min"]), "Final waking at"),
            (str(stats["awakenings"]), "Awakenings"), (hm(stats["awake_in_sleep"]), "Awake during sleep"),
            (f'{stats["n3_pct"]:.0f}%', "Deep sleep"), (f'{stats["rem_pct"]:.0f}%', "REM sleep"),
            (f'{stats["light_pct"]:.0f}%', "Light sleep"),
            (hm(stats["rem_latency"]) if stats["rem_latency"] is not None else "none", "Time to first REM"),
        ]
        st.markdown('<div class="stat-grid">' + "".join(f'<div class="stat"><b>{v}</b><span>{l}</span></div>' for v, l in items) + '</div>',
                    unsafe_allow_html=True)

        tips, products = recommendations(stats)
        st.markdown('<div class="rule"></div><div class="heading">For tomorrow night</div>', unsafe_allow_html=True)
        st.markdown("".join(f'<div class="tip"><b>{t}</b><p>{d}</p></div>' for t, d in tips), unsafe_allow_html=True)
        if products:
            st.markdown('<div class="heading" style="margin-top:30px">Things that might help</div>'
                        '<div class="hint">Types of product, not brand recommendations.</div>', unsafe_allow_html=True)
            st.markdown('<div class="chips">' + "".join(f'<div class="chip"><b>{p}</b><span>{w}</span></div>' for p, w in products) + '</div>',
                        unsafe_allow_html=True)
        st.markdown('<div class="fine">These are general sleep-hygiene tips from simple rules, based on an automatic estimate of your sleep. '
                    'They are not medical advice. If you often sleep badly or feel very sleepy in the day, talk to a doctor.</div>',
                    unsafe_allow_html=True)

# ---------------------- tab 3: smart alarm ----------------------
with tab_alarm:
    st.markdown('<div class="heading" style="margin-top:14px">Smart alarm</div>'
                '<div class="hint">Tell it when you need to be up. It looks for your lightest sleep in the minutes before that time, '
                'because waking from deep sleep leaves you groggy.</div>', unsafe_allow_html=True)
    default = int(min(stats["onset_min"] + 450, stats["wake_min"] - 5)) if stats else int(total_min * 0.8)
    default = max(default, 0)
    c1, c2, c3 = st.columns(3)
    hrs = c1.number_input("Hours into the night", 0, max(int(total_min // 60), 0), default // 60, key=f"ah_{n}")
    mins = c2.number_input("Minutes", 0, 59, default % 60, key=f"am_{n}")
    early = c3.selectbox("Wake me up to this early (minutes)", [15, 30, 45], index=1, key=f"ae_{n}")
    target = min(hrs * 60 + mins, total_min - 0.5)
    result = best_wake_time(pred, target, early)
    best_stage, target_stage = STAGES[result["best_stage"]], STAGES[result["target_stage"]]

    if result["minutes_early"] == 0:
        message = f"Your wake-up time ({clock(target)}) already falls in {FRIENDLY[target_stage]}, which is a good moment to get up."
    else:
        message = (f"At your exact wake-up time ({clock(target)}) you would be in {FRIENDLY[target_stage]}. "
                   f"Waking {result['minutes_early']:g} minutes earlier catches you in {FRIENDLY[best_stage]}, which is an easier moment to wake.")
    col_a, col_b = st.columns([2, 3], gap="large")
    with col_a:
        st.markdown(f'<div class="hint" style="margin-top:20px">BEST MOMENT TO WAKE</div><div class="clock">{clock(result["best_min"])}</div>'
                    f'<div class="stage-desc">{message}</div>', unsafe_allow_html=True)
    with col_b:
        st.markdown(scene_html(best_stage), unsafe_allow_html=True)

with st.expander("About Somnia"):
    st.write("Somnia reads an EEG recording in 30-second windows and labels each one as Wake, N1, N2, N3 or REM, "
             "using a 1D CNN trained from scratch on the Sleep-EDF dataset. It is an educational demo, not a medical device.")

st.markdown('<div class="foot">SOMNIA</div>', unsafe_allow_html=True)

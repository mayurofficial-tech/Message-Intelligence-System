import math
import re
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

st.set_page_config(
    page_title="SpamScope · Message Spam Intelligence",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = [
    "message_length", "word_count", "num_urls", "num_digits", "num_special_chars",
    "spam_keyword_score", "legit_keyword_score", "sender_activity_score",
    "sender_account_age_days", "messages_sent_last_24h", "hour_of_day", "day_of_week",
]

MODEL_FILES = {
    "KNN": ("best_knn.pkl", "K-Nearest Neighbors", "Compares the message with the most similar known messages."),
    "SVC": ("best_svm.pkl", "Support Vector Classifier", "Draws the best boundary between spam and ham."),
    "NB": ("best_nb.pkl", "Naive Bayes", "Fast probability-based classifier."),
}

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

DEFAULTS = {
    "message_length": 100, "word_count": 20, "num_urls": 0, "num_digits": 0,
    "num_special_chars": 2, "spam_keyword_score": 0.0, "legit_keyword_score": 0.0,
    "sender_activity_score": 0.5, "sender_account_age_days": 365,
    "messages_sent_last_24h": 5, "hour_of_day": 12, "day_of_week": 2,
}

PRESETS = {
    "✅ Normal chat": {
        "message_length": 64, "word_count": 12, "num_urls": 0, "num_digits": 0,
        "num_special_chars": 2, "spam_keyword_score": 0.0, "legit_keyword_score": 3.0,
        "sender_activity_score": 0.6, "sender_account_age_days": 900,
        "messages_sent_last_24h": 6, "hour_of_day": 15, "day_of_week": 1,
    },
    "🤔 Suspicious offer": {
        "message_length": 150, "word_count": 26, "num_urls": 1, "num_digits": 6,
        "num_special_chars": 8, "spam_keyword_score": 2.0, "legit_keyword_score": 1.0,
        "sender_activity_score": 0.4, "sender_account_age_days": 40,
        "messages_sent_last_24h": 40, "hour_of_day": 22, "day_of_week": 5,
    },
    "🚨 Obvious spam": {
        "message_length": 240, "word_count": 38, "num_urls": 4, "num_digits": 18,
        "num_special_chars": 25, "spam_keyword_score": 8.0, "legit_keyword_score": 0.0,
        "sender_activity_score": 0.95, "sender_account_age_days": 2,
        "messages_sent_last_24h": 400, "hour_of_day": 3, "day_of_week": 6,
    },
}


def H(html: str) -> str:
    """Flatten HTML so Markdown never mistakes indented lines for a code block."""
    return " ".join(line.strip() for line in html.strip().splitlines())


# ----------------------------------------------------------------------------
# Illustrations (inline SVG, no external images needed)
# ----------------------------------------------------------------------------
HERO_SVG = """
<svg viewBox="0 0 220 180" xmlns="http://www.w3.org/2000/svg" class="art">
  <circle class="ring" cx="110" cy="90" r="62" fill="none" stroke="#3D7BFF" stroke-width="1.5"/>
  <circle class="ring r2" cx="110" cy="90" r="62" fill="none" stroke="#3D7BFF" stroke-width="1.5"/>
  <circle cx="110" cy="90" r="78" fill="none" stroke="#243452" stroke-width="1" stroke-dasharray="3 6"/>
  <g class="float">
    <rect x="52" y="52" width="116" height="80" rx="12" fill="#17233A" stroke="#3D7BFF" stroke-width="2"/>
    <path d="M56 60 L110 100 L164 60" fill="none" stroke="#3D7BFF" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    <rect class="sweep" x="54" y="54" width="112" height="5" rx="2.5" fill="#2ED39B"/>
    <g transform="translate(150 112)">
      <path d="M0 -24 L21 -15 V4 C21 17 10 25 0 30 C-10 25 -21 17 -21 4 V-15 Z" fill="#2ED39B"/>
      <path d="M-9 3 L-2 10 L10 -6" fill="none" stroke="#0B1220" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
  </g>
  <circle cx="30" cy="40" r="4" fill="#FFB547" class="blink"/>
  <circle cx="196" cy="62" r="3" fill="#FF5C6C" class="blink b2"/>
  <circle cx="186" cy="150" r="4" fill="#3D7BFF" class="blink b3"/>
</svg>
"""

EMPTY_SVG = """
<svg viewBox="0 0 200 150" xmlns="http://www.w3.org/2000/svg" class="art small">
  <g class="float">
    <rect x="32" y="40" width="112" height="76" rx="12" fill="#17233A" stroke="#3D7BFF" stroke-width="2"/>
    <path d="M36 48 L88 86 L140 48" fill="none" stroke="#3D7BFF" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="136" cy="98" r="22" fill="#0B1220" stroke="#2ED39B" stroke-width="4"/>
    <line x1="152" y1="114" x2="170" y2="132" stroke="#2ED39B" stroke-width="6" stroke-linecap="round"/>
  </g>
</svg>
"""

SPAM_ICON = """
<svg viewBox="0 0 72 64" xmlns="http://www.w3.org/2000/svg" width="78" height="70">
  <rect x="4" y="10" width="50" height="36" rx="6" fill="#fff"/>
  <path d="M8 16 L29 32 L50 16" fill="none" stroke="#F0434F" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  <polygon points="52,24 70,58 34,58" fill="#FFB547" stroke="#fff" stroke-width="3" stroke-linejoin="round"/>
  <rect x="50.5" y="34" width="3" height="12" rx="1.5" fill="#0B1220"/>
  <circle cx="52" cy="51" r="2.2" fill="#0B1220"/>
</svg>
"""

HAM_ICON = """
<svg viewBox="0 0 72 64" xmlns="http://www.w3.org/2000/svg" width="78" height="70">
  <rect x="4" y="10" width="50" height="36" rx="6" fill="#fff"/>
  <path d="M8 16 L29 32 L50 16" fill="none" stroke="#25C492" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="54" cy="44" r="16" fill="#04281D" stroke="#fff" stroke-width="3"/>
  <path d="M46 44 L52 50 L62 38" fill="none" stroke="#2ED39B" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

SCAN_SVG = EMPTY_SVG.replace(
    '<line x1="152"', '<rect class="sweep2" x="34" y="42" width="108" height="5" rx="2.5" fill="#2ED39B"/><line x1="152"'
)

# ----------------------------------------------------------------------------
# Styling (works with a dark base theme; see config.toml)
# ----------------------------------------------------------------------------
STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Nunito+Sans:wght@400;600;700&display=swap');

@property --num { syntax: '<integer>'; inherits: false; initial-value: 0; }

:root {
    --bg: #0B1220; --panel: #121C2F; --panel2: #17233A; --line: #243452;
    --text: #E8EEF8; --muted: #8EA0BC;
    --blue: #3D7BFF; --spam: #F0434F; --ham: #25C492; --amber: #FFB547;
}

html, body, .stApp { font-family: 'Nunito Sans', sans-serif; }
.stApp { background: radial-gradient(1200px 500px at 85% -10%, #14264A 0%, var(--bg) 60%); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1180px; }

h1, h2, h3, h4, h5 { font-family: 'Sora', sans-serif !important; color: var(--text) !important; letter-spacing: -0.01em; }
.stMarkdown p, .stMarkdown li { color: var(--text); }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label { color: var(--text) !important; font-weight: 600; }
[data-testid="stCaptionContainer"] { color: var(--muted) !important; }
[data-testid="stMetricLabel"] p { color: var(--muted) !important; }
[data-testid="stMetricValue"] { color: var(--text) !important; font-family: 'Sora', sans-serif; }

/* Sidebar */
section[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--line); }
.brand { display: flex; align-items: center; gap: 10px; margin: 4px 0 8px 0; }
.brand .name { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.25rem; color: var(--text); }
.side-title { font-family: 'Sora', sans-serif; font-weight: 600; color: var(--text); margin: 6px 0 2px 0; }

/* Inputs */
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="textarea"], div[data-baseweb="textarea"] textarea { background: var(--panel2) !important; border-radius: 12px !important; }
div[data-baseweb="textarea"] { border: 1px solid var(--line) !important; }
div[data-baseweb="textarea"]:focus-within { border-color: var(--blue) !important; box-shadow: 0 0 0 3px rgba(61,123,255,.25); }
div[data-baseweb="input"] { border: 1px solid var(--line) !important; }
div[data-baseweb="input"]:focus-within { border-color: var(--blue) !important; box-shadow: 0 0 0 3px rgba(61,123,255,.25); }
input, textarea { color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; }
button[data-testid="stNumberInputStepDown"], button[data-testid="stNumberInputStepUp"] { background: transparent !important; color: var(--muted) !important; }
div[data-baseweb="select"] > div { background: var(--panel2) !important; border: 1px solid var(--line) !important; border-radius: 12px !important; color: var(--text) !important; }
[data-baseweb="popover"] ul { background: var(--panel2) !important; }
[data-baseweb="popover"] li { color: var(--text) !important; }
[data-testid="stSlider"] [role="slider"] { background: var(--blue) !important; box-shadow: 0 0 0 4px rgba(61,123,255,.25); }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: var(--muted) !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--line);
    border-radius: 12px; font-weight: 700; transition: all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--blue); color: #fff; transform: translateY(-1px); }
section[data-testid="stSidebar"] .stButton > button { justify-content: flex-start; padding-left: 14px; }
section[data-testid="stSidebar"] .stButton > button:hover { transform: translateX(3px); }
button[data-testid="stBaseButton-primary"], button[kind="primary"] {
    background: linear-gradient(135deg, #3D7BFF, #6A5CFF) !important; color: #fff !important;
    border: none !important; padding: .7rem 1.2rem; font-size: 1.02rem;
    box-shadow: 0 8px 22px rgba(61,123,255,.35);
}
button[data-testid="stBaseButton-primary"]:hover, button[kind="primary"]:hover { transform: translateY(-2px); box-shadow: 0 12px 28px rgba(61,123,255,.5); }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { color: var(--muted); font-weight: 700; padding: 10px 18px; }
.stTabs [aria-selected="true"] { color: var(--text) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--blue) !important; }
.stTabs [data-baseweb="tab-border"] { background: var(--line) !important; }

/* Hero */
.hero {
    background: linear-gradient(135deg, #0F1B33 0%, #142A52 100%);
    border: 1px solid var(--line); border-radius: 24px; padding: 30px 38px;
    display: flex; align-items: center; justify-content: space-between; gap: 20px;
    overflow: hidden; margin-bottom: 22px;
}
.hero .badge {
    display: inline-flex; align-items: center; gap: 8px; font-size: .82rem; color: #BFD0EA;
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14);
    padding: 4px 12px; border-radius: 999px; margin-bottom: 14px;
}
.hero .live { width: 8px; height: 8px; border-radius: 50%; background: var(--ham); animation: livepulse 1.6s infinite; }
.hero .title { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 2.6rem; color: #fff; line-height: 1.1; margin-bottom: 8px; }
.hero .lead { color: #B8C6DB; font-size: 1.05rem; max-width: 560px; line-height: 1.5; }
.hero .chips { margin-top: 18px; display: flex; gap: 10px; flex-wrap: wrap; }
.chip { background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.15); padding: 5px 13px; border-radius: 999px; font-size: .84rem; color: #E6EEFB; }
.hero .art-wrap { flex-shrink: 0; width: 250px; }
svg.art { width: 100%; height: auto; overflow: visible; }
svg.art.small { max-width: 190px; display: block; margin: 0 auto; }

/* Cards */
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 18px; padding: 22px 24px; margin-bottom: 16px; }
.section-title { font-family: 'Sora', sans-serif; font-weight: 600; font-size: 1.05rem; color: var(--text); margin-bottom: 4px; }
.section-sub { color: var(--muted); font-size: .92rem; margin-bottom: 10px; }
.empty { text-align: center; }
.empty .section-sub { max-width: 330px; margin: 6px auto 0 auto; }

/* Verdict */
.verdict { display: flex; align-items: center; gap: 18px; border-radius: 20px; padding: 22px 26px; margin-bottom: 16px; }
.verdict.spam { background: linear-gradient(135deg, #F0434F, #D6336C); color: #fff; }
.verdict.ham { background: linear-gradient(135deg, #25C492, #1BA97F); color: #04281D; }
.verdict .big { font-family: 'Sora', sans-serif; font-size: 1.6rem; font-weight: 700; line-height: 1.2; }
.verdict .small { opacity: .93; margin-top: 6px; font-size: .97rem; }
.verdict .v-icon svg { animation: float 2.6s ease-in-out infinite; display: block; }

/* Risk meter */
.pct { font-family: 'Sora', sans-serif; counter-reset: num var(--num); }
.pct::before { content: counter(num) "%"; }
.meter { position: relative; height: 14px; border-radius: 999px; margin: 18px 0 4px 0;
    background: linear-gradient(90deg, var(--ham) 0%, var(--amber) 50%, var(--spam) 100%); }
.pin { position: absolute; top: -7px; width: 8px; height: 28px; border-radius: 5px; background: #fff;
    border: 2px solid var(--bg); transform: translateX(-50%); box-shadow: 0 2px 10px rgba(0,0,0,.5); }
.meter-labels { display: flex; justify-content: space-between; font-size: .8rem; color: var(--muted); margin-top: 10px; }

/* Flags */
.flag { display: flex; gap: 12px; align-items: flex-start; padding: 10px 0; border-bottom: 1px solid var(--line); font-size: .95rem; color: var(--text); }
.flag:last-child { border-bottom: none; padding-bottom: 0; }
.dot { width: 10px; height: 10px; border-radius: 50%; margin-top: 7px; flex-shrink: 0; }
.dot.bad { background: var(--spam); box-shadow: 0 0 10px var(--spam); }
.dot.warn { background: var(--amber); }
.dot.good { background: var(--ham); }

/* Scanning */
.scanbox { text-align: center; }
.loader { display: inline-flex; gap: 6px; margin-top: 10px; }
.loader i { width: 8px; height: 8px; border-radius: 50%; background: var(--blue); animation: bounce 1s infinite ease-in-out; }
.loader i:nth-child(2) { animation-delay: .15s; }
.loader i:nth-child(3) { animation-delay: .3s; }

/* Illustration animations */
.float { animation: float 4s ease-in-out infinite; }
.ring { transform-origin: center; transform-box: fill-box; animation: ping 3.2s ease-out infinite; }
.ring.r2 { animation-delay: 1.6s; }
.sweep { animation: sweep 2.8s ease-in-out infinite; }
.sweep2 { animation: sweep2 1s ease-in-out infinite; }
.blink { animation: blink 2.4s ease-in-out infinite; }
.blink.b2 { animation-delay: .8s; }
.blink.b3 { animation-delay: 1.5s; }

@keyframes float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-7px); } }
@keyframes ping { 0% { transform: scale(.85); opacity: .7; } 100% { transform: scale(1.35); opacity: 0; } }
@keyframes sweep { 0% { transform: translateY(0); opacity: 0; } 15%, 85% { opacity: .9; } 100% { transform: translateY(70px); opacity: 0; } }
@keyframes sweep2 { 0% { transform: translateY(0); } 100% { transform: translateY(64px); } }
@keyframes blink { 0%,100% { opacity: .25; } 50% { opacity: 1; } }
@keyframes livepulse { 0% { box-shadow: 0 0 0 0 rgba(37,196,146,.6); } 100% { box-shadow: 0 0 0 10px rgba(37,196,146,0); } }
@keyframes bounce { 0%,80%,100% { transform: scale(.6); opacity: .5; } 40% { transform: scale(1.1); opacity: 1; } }
@keyframes fadein { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
.card, .verdict { animation: fadein .35s ease both; }

@media (max-width: 760px) {
    .hero { padding: 24px 22px; }
    .hero .art-wrap { display: none; }
    .hero .title { font-size: 2rem; }
    .verdict { flex-direction: column; text-align: center; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }
"""

# Two copies of each result animation (A/B). Switching between them on every
# analysis makes the browser replay the animation each time.
DYNAMIC_CSS = ""
for s in "AB":
    DYNAMIC_CSS += f"""
@keyframes pop{s} {{ 0% {{ transform: scale(.85); opacity: 0; }} 100% {{ transform: scale(1); opacity: 1; }} }}
@keyframes shake{s} {{ 0%,100% {{ transform: translateX(0); }} 20% {{ transform: translateX(-9px); }} 40% {{ transform: translateX(8px); }} 60% {{ transform: translateX(-5px); }} 80% {{ transform: translateX(3px); }} }}
@keyframes glow{s} {{ 0% {{ box-shadow: 0 0 0 0 rgba(240,67,79,.55); }} 100% {{ box-shadow: 0 0 0 22px rgba(240,67,79,0); }} }}
@keyframes slide{s} {{ from {{ left: 2%; }} to {{ left: var(--to); }} }}
@keyframes count{s} {{ from {{ --num: 0; }} to {{ --num: var(--to-num); }} }}
.verdict.spam.p{s} {{ animation: shake{s} .6s ease, glow{s} 1.6s ease-out .6s 2; }}
.verdict.ham.p{s} {{ animation: pop{s} .55s cubic-bezier(.2,1.4,.4,1); }}
.pin.p{s} {{ animation: slide{s} 1.3s cubic-bezier(.2,.8,.2,1) forwards; }}
.pct.p{s} {{ animation: count{s} 1.3s cubic-bezier(.2,.8,.2,1) forwards; }}
"""

st.markdown(f"<style>{STATIC_CSS}{DYNAMIC_CSS}</style>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
@st.cache_resource
def load_models():
    loaded, missing = {}, []
    for key, (filename, _, _) in MODEL_FILES.items():
        path = MODEL_DIR / filename
        if path.exists():
            loaded[key] = joblib.load(path)
        else:
            missing.append(str(path))
    return loaded, missing


models, missing_files = load_models()

if not models:
    st.error("No model files found. Place your .pkl files inside the `model` folder next to this app.")
    st.code("\n".join(missing_files))
    st.stop()


def spam_probability(model, X):
    """Probability (0-1) that the message is spam, or None if the model can't say."""
    try:
        proba = model.predict_proba(X)[0]
        classes = list(getattr(model, "classes_", [0, 1]))
        idx = classes.index(1) if 1 in classes else len(proba) - 1
        return float(proba[idx])
    except Exception:
        pass
    try:
        score = float(model.decision_function(X)[0])
        return 1 / (1 + math.exp(-score))
    except Exception:
        return None


def run_model(model, X):
    return int(model.predict(X)[0]), spam_probability(model, X)


def red_flags(v):
    flags = []
    if v["num_urls"] >= 3:
        flags.append(("bad", f"{v['num_urls']} links in one message is a strong spam signal."))
    elif v["num_urls"] >= 1:
        flags.append(("warn", f"The message contains {v['num_urls']} link(s). Check where they lead."))
    if v["spam_keyword_score"] >= 5:
        flags.append(("bad", "Many spam-style words (offer, win, free, urgent…)."))
    elif v["spam_keyword_score"] >= 2:
        flags.append(("warn", "Some spam-style words were used."))
    if v["legit_keyword_score"] >= 3 and v["spam_keyword_score"] < 2:
        flags.append(("good", "Wording looks like a normal conversation."))
    if v["sender_account_age_days"] < 7:
        flags.append(("bad", f"Sender account is only {v['sender_account_age_days']} day(s) old."))
    elif v["sender_account_age_days"] < 60:
        flags.append(("warn", "Sender account is fairly new."))
    elif v["sender_account_age_days"] >= 365:
        flags.append(("good", "Sender account is well established."))
    if v["messages_sent_last_24h"] >= 100:
        flags.append(("bad", f"Sender sent {v['messages_sent_last_24h']} messages in 24 hours, which looks like bulk sending."))
    elif v["messages_sent_last_24h"] >= 30:
        flags.append(("warn", "Sender is sending an unusually high number of messages."))
    if v["num_digits"] >= 10:
        flags.append(("warn", "Lots of digits (phone numbers, codes or amounts)."))
    if v["num_special_chars"] >= 15:
        flags.append(("warn", "Heavy use of special characters."))
    if v["hour_of_day"] <= 5:
        flags.append(("warn", "Sent late at night, when automated spam is common."))
    if v["word_count"] > v["message_length"] > 0:
        flags.append(("warn", "Word count is higher than message length. Please re-check your inputs."))
    if not flags:
        flags.append(("good", "No obvious warning signs in the inputs."))
    return flags


def risk_label(p):
    if p is None:
        return "Unknown"
    if p >= 0.75:
        return "High risk"
    if p >= 0.4:
        return "Medium risk"
    return "Low risk"


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
for k, val in DEFAULTS.items():
    st.session_state.setdefault(k, val)
st.session_state.setdefault("history", [])
st.session_state.setdefault("result", None)
st.session_state.setdefault("run_count", 0)
st.session_state.setdefault("msg_text", "")
st.session_state.setdefault("autofill_note", None)


def apply_preset(name):
    for k, val in PRESETS[name].items():
        st.session_state[k] = val
    st.session_state["result"] = None


def reset_all():
    for k, val in DEFAULTS.items():
        st.session_state[k] = val
    st.session_state["result"] = None
    st.session_state["msg_text"] = ""
    st.session_state["autofill_note"] = None


# ----------------------------------------------------------------------------
# Paste a message -> features are filled automatically
# ----------------------------------------------------------------------------
# NOTE: these word lists are a standard estimate. If your notebook used its own
# lists or formula for the keyword scores, replace them here to match training.
SPAM_WORDS = [
    "free", "win", "winner", "won", "prize", "cash", "offer", "urgent", "claim",
    "congratulations", "click", "limited", "bonus", "guaranteed", "lottery",
    "loan", "discount", "deal", "verify", "suspended", "reward", "gift",
    "act now", "click here", "risk free", "no cost", "exclusive", "selected",
    "password", "bank", "investment", "earn", "million", "dollars",
]
LEGIT_WORDS = [
    "meeting", "thanks", "thank", "please", "tomorrow", "today", "lunch",
    "dinner", "call", "project", "report", "schedule", "regards", "hello",
    "hi", "see you", "family", "home", "class", "homework", "office",
    "team", "review", "sorry", "ok", "okay", "yesterday", "morning",
]
URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)


def count_hits(text_lower, words):
    """Return (total hits, list of matched words)."""
    total, matched = 0, []
    for w in words:
        n = len(re.findall(r"\b" + re.escape(w) + r"\b", text_lower))
        if n:
            total += n
            matched.append(w)
    return total, matched


def extract_features(text):
    low = text.lower()
    spam_hits, spam_found = count_hits(low, SPAM_WORDS)
    legit_hits, legit_found = count_hits(low, LEGIT_WORDS)
    return {
        "message_length": len(text),
        "word_count": len(text.split()),
        "num_urls": len(URL_PATTERN.findall(text)),
        "num_digits": sum(ch.isdigit() for ch in text),
        "num_special_chars": sum(1 for ch in text if not ch.isalnum() and not ch.isspace()),
        "spam_keyword_score": float(spam_hits),
        "legit_keyword_score": float(legit_hits),
    }, spam_found, legit_found


def autofill_from_message():
    text = st.session_state.get("msg_text", "").strip()
    if not text:
        st.session_state["autofill_note"] = ("warn", "Paste a message first, then press Fill from message.")
        return
    feats, spam_found, legit_found = extract_features(text)
    for k, val in feats.items():
        st.session_state[k] = val
    st.session_state["result"] = None
    parts = [
        f"{feats['message_length']} characters, {feats['word_count']} words",
        f"{feats['num_urls']} link(s), {feats['num_digits']} digit(s)",
        "spam words: " + (", ".join(spam_found) if spam_found else "none"),
        "normal words: " + (", ".join(legit_found) if legit_found else "none"),
    ]
    st.session_state["autofill_note"] = ("ok", " · ".join(parts))


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        H("""
        <div class="brand">
          <svg viewBox="0 0 40 40" width="36" height="36" xmlns="http://www.w3.org/2000/svg">
            <rect width="40" height="40" rx="11" fill="#3D7BFF"/>
            <rect x="8" y="12" width="24" height="17" rx="4" fill="#fff"/>
            <path d="M10 15 L20 23 L30 15" fill="none" stroke="#3D7BFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
          <span class="name">SpamScope</span>
        </div>
        """),
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-title">Settings</div>', unsafe_allow_html=True)
    model_name = st.selectbox(
        "Classifier",
        list(models.keys()),
        format_func=lambda k: f"{k} · {MODEL_FILES[k][1]}",
    )
    st.caption(MODEL_FILES[model_name][2])

    threshold = st.slider(
        "Spam sensitivity", min_value=0.10, max_value=0.90, value=0.50, step=0.05,
        help="Lower = stricter (flags more messages). Higher = more relaxed. "
             "Works only for models that give a probability.",
    )

    st.divider()
    st.markdown('<div class="side-title">Try an example</div>', unsafe_allow_html=True)
    for name in PRESETS:
        st.button(name, key=f"preset_{name}", on_click=apply_preset, args=(name,), use_container_width=True)
    st.button("↺ Reset all fields", on_click=reset_all, use_container_width=True)

    if missing_files:
        st.warning("Some models are missing and were skipped.")

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    H(f"""
    <div class="hero">
      <div>
        <div class="badge"><span class="live"></span> {len(models)} ML models online</div>
        <div class="title">SpamScope</div>
        <div class="lead">Describe a message and its sender. Three machine-learning models tell you
        whether it is spam, how risky it is, and why.</div>
        <div class="chips">
          <span class="chip">Risk meter</span>
          <span class="chip">Model comparison</span>
          <span class="chip">Plain-language reasons</span>
          <span class="chip">Downloadable history</span>
        </div>
      </div>
      <div class="art-wrap">{HERO_SVG}</div>
    </div>
    """),
    unsafe_allow_html=True,
)

tab_analyze, tab_history, tab_help = st.tabs(["🔍 Analyze", "🕘 History", "💡 Help"])

# ----------------------------------------------------------------------------
# Analyze tab
# ----------------------------------------------------------------------------
with tab_analyze:
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        st.markdown('<div class="section-title">Quick start: paste a message</div><div class="section-sub">We count length, links, digits and keywords for you. You can still edit every value below.</div>', unsafe_allow_html=True)
        st.text_area(
            "Message text", key="msg_text", height=110,
            placeholder="Example: Congratulations! You won $1000. Click http://win-prize.com now to claim your free gift.",
            label_visibility="collapsed",
        )
        b1, b2 = st.columns([2, 1])
        b1.button("✨ Fill from message", on_click=autofill_from_message, use_container_width=True)
        b2.button("Clear text", on_click=lambda: st.session_state.update(msg_text="", autofill_note=None), use_container_width=True)
        note = st.session_state.get("autofill_note")
        if note:
            (st.success if note[0] == "ok" else st.warning)(
                ("Filled automatically. " + note[1]) if note[0] == "ok" else note[1]
            )
            if note[0] == "ok":
                st.caption("Keyword scores are estimates based on a standard word list. Adjust them below if you know better.")

        st.markdown('<div class="section-title" style="margin-top:18px;">1 · The message</div><div class="section-sub">What does the text look like?</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.number_input("Message length (characters)", min_value=0, key="message_length")
        c2.number_input("Word count", min_value=0, key="word_count")
        c1.number_input("Number of links (URLs)", min_value=0, key="num_urls")
        c2.number_input("Number of digits", min_value=0, key="num_digits")
        c1.number_input("Special characters (! $ % …)", min_value=0, key="num_special_chars")
        c2.number_input("Spam keyword score", min_value=0.0, step=0.5, key="spam_keyword_score",
                        help="Higher means more spam-like words.")
        st.number_input("Legitimate keyword score", min_value=0.0, step=0.5, key="legit_keyword_score",
                        help="Higher means more normal, trustworthy words.")

        st.markdown('<div class="section-title" style="margin-top:18px;">2 · The sender</div><div class="section-sub">Who sent it, and how do they behave?</div>', unsafe_allow_html=True)
        s1, s2 = st.columns(2)
        s1.number_input("Sender activity score", min_value=0.0, step=0.05, key="sender_activity_score")
        s2.number_input("Account age (days)", min_value=0, key="sender_account_age_days")
        st.number_input("Messages sent in last 24 hours", min_value=0, key="messages_sent_last_24h")

        st.markdown('<div class="section-title" style="margin-top:18px;">3 · When it was sent</div>', unsafe_allow_html=True)
        t1, t2 = st.columns(2)
        t1.slider("Hour of day", 0, 23, key="hour_of_day", format="%d:00")
        t2.selectbox("Day of week", options=list(range(7)), format_func=lambda i: DAYS[i], key="day_of_week")

        analyze = st.button("Analyze message", type="primary", use_container_width=True)

    values = {f: st.session_state[f] for f in FEATURES}

    if analyze:
        # Short scanning animation before the result
        scan_slot = right.empty()
        scan_slot.markdown(
            H(f"""
            <div class="card scanbox">
              {SCAN_SVG}
              <div class="section-title">Scanning message</div>
              <div class="section-sub">Checking text, sender and timing signals</div>
              <div class="loader"><i></i><i></i><i></i></div>
            </div>
            """),
            unsafe_allow_html=True,
        )
        time.sleep(1.2)

        X = pd.DataFrame([values], columns=FEATURES)
        pred, prob = run_model(models[model_name], X)
        if prob is not None:
            pred = int(prob >= threshold)

        votes = {}
        for name, m in models.items():
            p_label, p_prob = run_model(m, X)
            if p_prob is not None:
                p_label = int(p_prob >= threshold)
            votes[name] = (p_label, p_prob)

        scan_slot.empty()
        st.session_state["run_count"] += 1
        st.session_state["result"] = {
            "model": model_name, "pred": pred, "prob": prob,
            "votes": votes, "values": values, "n": st.session_state["run_count"],
        }
        st.session_state["history"].append({
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Model": model_name,
            "Verdict": "Spam" if pred == 1 else "Ham",
            "Spam probability": None if prob is None else round(prob, 3),
            **values,
        })
        st.toast("Spam detected" if pred == 1 else "Looks safe", icon="🚨" if pred == 1 else "✅")

    with right:
        res = st.session_state["result"]
        if res is None:
            st.markdown(
                H(f"""
                <div class="card empty">
                  {EMPTY_SVG}
                  <div class="section-title" style="margin-top:8px;">Your result will appear here</div>
                  <div class="section-sub">Fill in the details, or pick an example from the sidebar,
                  then press Analyze message.</div>
                </div>
                """),
                unsafe_allow_html=True,
            )
        else:
            pred, prob = res["pred"], res["prob"]
            phase = "AB"[res["n"] % 2]
            n_spam = sum(v[0] for v in res["votes"].values())
            n_total = len(res["votes"])

            if pred == 1:
                cls, icon = "spam", SPAM_ICON
                title, sub = "This looks like spam", "Do not click links or reply until you have verified the sender."
            else:
                cls, icon = "ham", HAM_ICON
                title, sub = "This looks safe (ham)", "No strong spam pattern found. Stay careful with unknown senders."
            st.markdown(
                H(f"""
                <div class="verdict {cls} p{phase}">
                  <div class="v-icon">{icon}</div>
                  <div><div class="big">{title}</div><div class="small">{sub}</div></div>
                </div>
                """),
                unsafe_allow_html=True,
            )

            if prob is not None:
                pct = round(prob * 100)
                st.markdown(
                    H(f"""
                    <div class="card">
                      <div class="section-title">Spam risk: <span class="pct p{phase}" style="--num:{pct}; --to-num:{pct};"></span> · {risk_label(prob)}</div>
                      <div class="meter"><div class="pin p{phase}" style="left:{max(2, min(98, pct))}%; --to:{max(2, min(98, pct))}%;"></div></div>
                      <div class="meter-labels"><span>Safe</span><span>Uncertain</span><span>Spam</span></div>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
            else:
                st.info("This model does not provide a probability, so only the verdict is shown.")

            flag_html = "".join(
                f'<div class="flag"><span class="dot {lvl}"></span><span>{txt}</span></div>'
                for lvl, txt in red_flags(res["values"])
            )
            st.markdown(
                H(f'<div class="card"><div class="section-title" style="margin-bottom:6px;">Why this result?</div>{flag_html}</div>'),
                unsafe_allow_html=True,
            )

            st.markdown('<div class="section-title">Do the models agree?</div>', unsafe_allow_html=True)
            st.caption(f"{n_spam} of {n_total} models say spam.")
            rows = [{
                "Model": MODEL_FILES[name][1],
                "Verdict": "🚨 Spam" if lbl == 1 else "✅ Ham",
                "Spam probability": None if p is None else round(p * 100, 1),
            } for name, (lbl, p) in res["votes"].items()]
            st.dataframe(
                pd.DataFrame(rows), hide_index=True, use_container_width=True,
                column_config={"Spam probability": st.column_config.ProgressColumn(
                    "Spam probability", min_value=0, max_value=100, format="%.1f%%")},
            )
            if 0 < n_spam < n_total:
                st.warning("The models disagree. Treat this message with extra caution.")

# ----------------------------------------------------------------------------
# History tab
# ----------------------------------------------------------------------------
with tab_history:
    hist = st.session_state["history"]
    if not hist:
        st.markdown(
            H(f'<div class="card empty">{EMPTY_SVG}<div class="section-title">No checks yet</div>'
              '<div class="section-sub">Analyze a message and it will be saved here for this session.</div></div>'),
            unsafe_allow_html=True,
        )
    else:
        df = pd.DataFrame(hist)
        m1, m2, m3 = st.columns(3)
        m1.metric("Messages checked", len(df))
        m2.metric("Spam found", int((df["Verdict"] == "Spam").sum()))
        m3.metric("Ham found", int((df["Verdict"] == "Ham").sum()))
        st.dataframe(df.iloc[::-1], hide_index=True, use_container_width=True)
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download history (CSV)", df.to_csv(index=False).encode("utf-8"),
            file_name="spamscope_history.csv", mime="text/csv", use_container_width=True,
        )
        if d2.button("Clear history", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()

# ----------------------------------------------------------------------------
# Help tab
# ----------------------------------------------------------------------------
with tab_help:
    st.markdown("#### How to use SpamScope")
    st.markdown(
        """
1. Pick a classifier in the sidebar, or keep the default.
2. Paste a message and press **Fill from message**, or enter the details by hand, or press an example button in the sidebar.
3. Press **Analyze message** to see the verdict, risk meter and reasons.
4. Open **History** to review earlier checks or download them.
        """
    )
    st.markdown("#### What each input means")
    st.dataframe(
        pd.DataFrame({
            "Input": ["Spam keyword score", "Legitimate keyword score", "Sender activity score",
                      "Account age", "Messages in 24 hours", "Hour of day / Day of week"],
            "Meaning": [
                "How many spam-like words the message contains.",
                "How many normal, trustworthy words the message contains.",
                "How active the sender has been overall.",
                "How long the sender account has existed. New accounts are riskier.",
                "Bulk senders usually send far more than normal users.",
                "When the message was sent. Day 0 is Monday.",
            ],
        }),
        hide_index=True, use_container_width=True,
    )
    st.caption("This tool gives a prediction, not a guarantee. Always verify unknown senders yourself.")

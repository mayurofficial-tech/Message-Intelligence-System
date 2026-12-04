import math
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
    "message_length",
    "word_count",
    "num_urls",
    "num_digits",
    "num_special_chars",
    "spam_keyword_score",
    "legit_keyword_score",
    "sender_activity_score",
    "sender_account_age_days",
    "messages_sent_last_24h",
    "hour_of_day",
    "day_of_week",
]

MODEL_FILES = {
    "KNN": ("best_knn.pkl", "K-Nearest Neighbors", "Compares the message with the most similar known messages."),
    "SVC": ("best_svm.pkl", "Support Vector Classifier", "Draws the best boundary between spam and ham."),
    "NB": ("best_nb.pkl", "Naive Bayes", "Fast probability-based classifier."),
}

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

DEFAULTS = {
    "message_length": 100,
    "word_count": 20,
    "num_urls": 0,
    "num_digits": 0,
    "num_special_chars": 2,
    "spam_keyword_score": 0.0,
    "legit_keyword_score": 0.0,
    "sender_activity_score": 0.5,
    "sender_account_age_days": 365,
    "messages_sent_last_24h": 5,
    "hour_of_day": 12,
    "day_of_week": 2,
}

# Ready-made examples so a new user can try the app in one click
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

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Nunito+Sans:wght@400;600;700&display=swap');

:root {
    --ink: #101B2D;
    --mist: #EEF3F8;
    --blue: #2F6BFF;
    --spam: #E5484D;
    --ham: #18A67A;
    --amber: #F5A524;
    --card: #FFFFFF;
    --line: #DCE4EE;
    --muted: #5B6B80;
}

html, body, [class*="css"], .stApp { font-family: 'Nunito Sans', sans-serif; }
.stApp { background: var(--mist); }
h1, h2, h3, h4 { font-family: 'Sora', sans-serif !important; color: var(--ink); letter-spacing: -0.01em; }

.block-container { padding-top: 1.6rem; max-width: 1180px; }

/* Hero */
.hero {
    background: var(--ink);
    border-radius: 22px;
    padding: 34px 38px;
    color: #fff;
    position: relative;
    overflow: hidden;
    margin-bottom: 22px;
}
.hero::after {
    content: "";
    position: absolute; right: -60px; top: -60px;
    width: 280px; height: 280px; border-radius: 50%;
    background: radial-gradient(circle, rgba(47,107,255,.55), rgba(47,107,255,0) 70%);
}
.hero h1 { color: #fff !important; font-size: 2.3rem; margin: 0 0 6px 0; }
.hero p { color: #B8C6DB; margin: 0; font-size: 1.05rem; max-width: 620px; }
.hero .chips { margin-top: 18px; display: flex; gap: 10px; flex-wrap: wrap; }
.chip {
    background: rgba(255,255,255,.1);
    border: 1px solid rgba(255,255,255,.18);
    padding: 5px 13px; border-radius: 999px; font-size: .85rem; color: #E6EEFB;
}

/* Cards */
.card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 22px 24px;
    margin-bottom: 16px;
}
.section-title { font-family: 'Sora', sans-serif; font-weight: 600; font-size: 1.05rem; color: var(--ink); margin-bottom: 4px; }
.section-sub { color: var(--muted); font-size: .92rem; margin-bottom: 10px; }

/* Verdict */
.verdict { border-radius: 18px; padding: 24px 26px; color: #fff; margin-bottom: 16px; }
.verdict.spam { background: var(--spam); }
.verdict.ham { background: var(--ham); }
.verdict.mixed { background: var(--amber); color: var(--ink); }
.verdict .big { font-family: 'Sora', sans-serif; font-size: 1.7rem; font-weight: 700; line-height: 1.2; }
.verdict .small { opacity: .92; margin-top: 6px; font-size: .98rem; }

/* Risk meter */
.meter-wrap { margin: 6px 0 4px 0; }
.meter {
    position: relative; height: 14px; border-radius: 999px;
    background: linear-gradient(90deg, var(--ham) 0%, var(--amber) 50%, var(--spam) 100%);
}
.meter .pin {
    position: absolute; top: -6px; width: 6px; height: 26px; border-radius: 4px;
    background: var(--ink); border: 2px solid #fff; transform: translateX(-50%);
}
.meter-labels { display: flex; justify-content: space-between; font-size: .8rem; color: var(--muted); margin-top: 8px; }

/* Flags */
.flag { display: flex; gap: 10px; align-items: flex-start; padding: 9px 0; border-bottom: 1px solid var(--line); font-size: .95rem; }
.flag:last-child { border-bottom: none; }
.dot { width: 10px; height: 10px; border-radius: 50%; margin-top: 7px; flex-shrink: 0; }
.dot.bad { background: var(--spam); }
.dot.warn { background: var(--amber); }
.dot.good { background: var(--ham); }

/* Buttons */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    border-radius: 12px; font-weight: 700; border: 1px solid var(--line);
    transition: transform .08s ease;
}
.stButton > button:active { transform: scale(.98); }
div[data-testid="stFormSubmitButton"] > button,
button[kind="primary"] {
    background: var(--blue) !important; color: #fff !important; border: none !important;
    padding: .65rem 1.2rem;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; font-weight: 700; padding: 10px 18px; }

section[data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--line); }

@media (max-width: 700px) {
    .hero { padding: 24px 22px; }
    .hero h1 { font-size: 1.7rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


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
    """Return the probability (0-1) that the message is spam, or None if the model can't say."""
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
    pred = int(model.predict(X)[0])
    prob = spam_probability(model, X)
    return pred, prob


def build_input(values):
    return pd.DataFrame([values], columns=FEATURES)


def red_flags(v):
    """Plain-language reasons, so the user understands the result."""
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
    if v["word_count"] > v["message_length"] and v["message_length"] > 0:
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


def apply_preset(name):
    for k, val in PRESETS[name].items():
        st.session_state[k] = val
    st.session_state["result"] = None


def reset_all():
    for k, val in DEFAULTS.items():
        st.session_state[k] = val
    st.session_state["result"] = None


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    model_name = st.selectbox(
        "Classifier",
        list(models.keys()),
        format_func=lambda k: f"{k} · {MODEL_FILES[k][1]}",
    )
    st.caption(MODEL_FILES[model_name][2])

    threshold = st.slider(
        "Spam sensitivity",
        min_value=0.10, max_value=0.90, value=0.50, step=0.05,
        help="Lower = stricter (flags more messages). Higher = more relaxed. "
             "Only works for models that give a probability.",
    )

    st.divider()
    st.markdown("### 🧪 Try an example")
    for name in PRESETS:
        st.button(name, key=f"preset_{name}", on_click=apply_preset, args=(name,), use_container_width=True)
    st.button("↺ Reset all fields", on_click=reset_all, use_container_width=True)

    if missing_files:
        st.warning("Some models are missing and were skipped.")

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>SpamScope</h1>
        <p>Describe a message and its sender. Three machine-learning models will tell you
        whether it is spam, how risky it is, and why.</p>
        <div class="chips">
            <span class="chip">3 ML models</span>
            <span class="chip">Risk meter</span>
            <span class="chip">Plain-language reasons</span>
            <span class="chip">Downloadable history</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_analyze, tab_history, tab_help = st.tabs(["🔍 Analyze", "🕘 History", "💡 Help"])

# ----------------------------------------------------------------------------
# Analyze tab
# ----------------------------------------------------------------------------
with tab_analyze:
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        st.markdown('<div class="section-title">1 · The message</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">What does the text look like?</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.number_input("Message length (characters)", min_value=0, key="message_length")
        c2.number_input("Word count", min_value=0, key="word_count")
        c1.number_input("Number of links (URLs)", min_value=0, key="num_urls")
        c2.number_input("Number of digits", min_value=0, key="num_digits")
        c1.number_input("Special characters (! $ % …)", min_value=0, key="num_special_chars")
        c2.number_input(
            "Spam keyword score", min_value=0.0, step=0.5, key="spam_keyword_score",
            help="Higher means more spam-like words.",
        )
        st.number_input(
            "Legitimate keyword score", min_value=0.0, step=0.5, key="legit_keyword_score",
            help="Higher means more normal, trustworthy words.",
        )

        st.markdown('<div class="section-title" style="margin-top:14px;">2 · The sender</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Who sent it, and how do they behave?</div>', unsafe_allow_html=True)
        s1, s2 = st.columns(2)
        s1.number_input("Sender activity score", min_value=0.0, step=0.05, key="sender_activity_score")
        s2.number_input("Account age (days)", min_value=0, key="sender_account_age_days")
        st.number_input("Messages sent in last 24 hours", min_value=0, key="messages_sent_last_24h")

        st.markdown('<div class="section-title" style="margin-top:14px;">3 · When it was sent</div>', unsafe_allow_html=True)
        t1, t2 = st.columns(2)
        t1.slider("Hour of day", 0, 23, key="hour_of_day", format="%d:00")
        t2.selectbox("Day of week", options=list(range(7)), format_func=lambda i: DAYS[i], key="day_of_week")

        analyze = st.button("Analyze message", type="primary", use_container_width=True)

    values = {f: st.session_state[f] for f in FEATURES}

    if analyze:
        X = build_input(values)
        pred, prob = run_model(models[model_name], X)
        if prob is not None:
            pred = int(prob >= threshold)

        votes = {}
        for name, m in models.items():
            p_label, p_prob = run_model(m, X)
            if p_prob is not None:
                p_label = int(p_prob >= threshold)
            votes[name] = (p_label, p_prob)

        st.session_state["result"] = {
            "model": model_name, "pred": pred, "prob": prob,
            "votes": votes, "values": values,
        }
        st.session_state["history"].append({
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Model": model_name,
            "Verdict": "Spam" if pred == 1 else "Ham",
            "Spam probability": None if prob is None else round(prob, 3),
            **values,
        })

    with right:
        res = st.session_state["result"]
        if res is None:
            st.markdown(
                """
                <div class="card">
                    <div class="section-title">Your result will appear here</div>
                    <div class="section-sub">
                        Fill in the details on the left, or pick an example from the sidebar,
                        then press <b>Analyze message</b>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            pred, prob = res["pred"], res["prob"]
            n_spam = sum(v[0] for v in res["votes"].values())
            n_total = len(res["votes"])

            if pred == 1:
                cls, title = "spam", "🚨 This looks like spam"
                sub = "Do not click links or reply until you have verified the sender."
            else:
                cls, title = "ham", "✅ This looks safe (ham)"
                sub = "No strong spam pattern detected. Stay careful with unknown senders."
            st.markdown(
                f'<div class="verdict {cls}"><div class="big">{title}</div>'
                f'<div class="small">{sub}</div></div>',
                unsafe_allow_html=True,
            )

            if prob is not None:
                pct = round(prob * 100)
                st.markdown(
                    f"""
                    <div class="card">
                        <div class="section-title">Spam risk: {pct}% · {risk_label(prob)}</div>
                        <div class="meter-wrap">
                            <div class="meter"><div class="pin" style="left:{max(2, min(98, pct))}%"></div></div>
                            <div class="meter-labels"><span>Safe</span><span>Uncertain</span><span>Spam</span></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.info("This model does not provide a probability, so only the verdict is shown.")

            st.markdown('<div class="card"><div class="section-title">Why this result?</div>', unsafe_allow_html=True)
            flag_html = "".join(
                f'<div class="flag"><span class="dot {lvl}"></span><span>{txt}</span></div>'
                for lvl, txt in red_flags(res["values"])
            )
            st.markdown(flag_html + "</div>", unsafe_allow_html=True)

            st.markdown('<div class="section-title">Do the models agree?</div>', unsafe_allow_html=True)
            st.caption(f"{n_spam} of {n_total} models say spam.")
            rows = []
            for name, (lbl, p) in res["votes"].items():
                rows.append({
                    "Model": MODEL_FILES[name][1],
                    "Verdict": "🚨 Spam" if lbl == 1 else "✅ Ham",
                    "Spam probability": None if p is None else round(p * 100, 1),
                })
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Spam probability": st.column_config.ProgressColumn(
                        "Spam probability", min_value=0, max_value=100, format="%.1f%%"
                    )
                },
            )
            if 0 < n_spam < n_total:
                st.warning("The models disagree. Treat this message with extra caution.")

# ----------------------------------------------------------------------------
# History tab
# ----------------------------------------------------------------------------
with tab_history:
    hist = st.session_state["history"]
    if not hist:
        st.info("No checks yet. Analyze a message and it will be saved here for this session.")
    else:
        df = pd.DataFrame(hist)
        m1, m2, m3 = st.columns(3)
        m1.metric("Messages checked", len(df))
        m2.metric("Spam found", int((df["Verdict"] == "Spam").sum()))
        m3.metric("Ham found", int((df["Verdict"] == "Ham").sum()))
        st.dataframe(df.iloc[::-1], hide_index=True, use_container_width=True)
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download history (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            file_name="spamscope_history.csv",
            mime="text/csv",
            use_container_width=True,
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
1. Pick a classifier in the sidebar, or leave the default.
2. Enter the message details, or press an example button in the sidebar.
3. Press **Analyze message** to see the verdict, the risk meter and the reasons.
4. Open **History** to review earlier checks or download them.
        """
    )
    st.markdown("#### What each input means")
    st.dataframe(
        pd.DataFrame({
            "Input": [
                "Spam keyword score", "Legitimate keyword score", "Sender activity score",
                "Account age", "Messages in 24 hours", "Hour of day / Day of week",
            ],
            "Meaning": [
                "How many spam-like words the message contains.",
                "How many normal, trustworthy words the message contains.",
                "How active the sender has been overall.",
                "How long the sender account has existed. New accounts are riskier.",
                "Bulk senders usually send far more than normal users.",
                "When the message was sent. Day 0 is Monday.",
            ],
        }),
        hide_index=True,
        use_container_width=True,
    )
    st.caption("This tool gives a prediction, not a guarantee. Always verify unknown senders yourself.")

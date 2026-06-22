"""
app.py

Titanic Survival Prediction - Interactive Web Application
Styled to match the cinematic dark Titanic UI design
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
import math

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────
# Load Model & Encoders
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = joblib.load("models/logistic_regression.pkl")
    encoders = joblib.load("models/label_encoders.pkl")
    return model, encoders

model, label_encoders = load_artifacts()

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def get_age_group(age):
    if age <= 12:
        return "Child"
    elif age <= 18:
        return "Teen"
    elif age <= 35:
        return "Young Adult"
    elif age <= 60:
        return "Adult"
    else:
        return "Senior"

def get_fare_group(fare):
    if fare <= 10:
        return "Low"
    elif fare <= 30:
        return "Medium"
    elif fare <= 100:
        return "High"
    else:
        return "Luxury"

def predict_survival(pclass, sex, age, sibsp, parch, fare, embarked, title):
    family_size = sibsp + parch + 1
    is_alone    = 1 if family_size == 1 else 0
    age_group   = get_age_group(age)
    fare_group  = get_fare_group(fare)

    sex_enc      = label_encoders["Sex"].transform([sex])[0]
    embarked_enc = label_encoders["Embarked"].transform([embarked])[0]
    title_enc    = label_encoders["Title"].transform([title])[0]
    age_enc      = label_encoders["AgeGroup"].transform([age_group])[0]
    fare_enc     = label_encoders["FareGroup"].transform([fare_group])[0]

    features = pd.DataFrame([[
        pclass, sex_enc, age, sibsp, parch, fare,
        embarked_enc, family_size, is_alone,
        title_enc, age_enc, fare_enc
    ]], columns=[
        "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
        "Embarked", "FamilySize", "IsAlone",
        "Title", "AgeGroup", "FareGroup"
    ])

    proba = model.predict_proba(features)[0][1]
    return proba

def draw_gauge(pct):
    """Return an SVG circular gauge for survival probability."""
    radius      = 80
    cx, cy      = 110, 110
    stroke_w    = 12
    circumference = 2 * math.pi * radius
    offset      = circumference * (1 - pct)

    color = "#22c55e" if pct >= 0.5 else "#ef4444"
    label = "Likely Survived" if pct >= 0.5 else "Did Not Survive"
    label_color = "#22c55e" if pct >= 0.5 else "#ef4444"
    pct_text = f"{int(round(pct * 100))}%"

    svg = (
        f'<svg viewBox="0 0 220 220" xmlns="http://www.w3.org/2000/svg" width="220" height="220">'
        f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="#1e293b" stroke-width="{stroke_w}"/>'
        f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="{color}" stroke-width="{stroke_w}" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}" '
        f'transform="rotate(-90 {cx} {cy})"/>'
        f'<text x="{cx}" y="{cy - 4}" text-anchor="middle" dominant-baseline="middle" '
        f'font-size="40" font-weight="800" fill="{color}" font-family="Georgia, serif">{pct_text}</text>'
        f'<text x="{cx}" y="{cy + 26}" text-anchor="middle" dominant-baseline="middle" '
        f'font-size="11" fill="#94a3b8" font-family="Arial, sans-serif" letter-spacing="2">SURVIVAL</text>'
        f'</svg>'
    )
    return svg, label, label_color

# ─────────────────────────────────────────────
# CSS — cinematic dark Titanic theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;800&family=Inter:wght@300;400;500;600&display=swap');

/* ── Global resets ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stMain"], .main, .block-container {
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
}

[data-testid="stApp"] {
    background: transparent !important;
}

/* ── Full-page background: self-contained ship + iceberg silhouette scene ── */
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 900px 500px at 18% 8%, rgba(255, 214, 130, 0.10), transparent 60%),
        linear-gradient(
            160deg,
            #060b18 0%,
            #0a1628 35%,
            #0d1f38 65%,
            #060b18 100%
        ) !important;
    min-height: 100vh;
    position: relative;
    overflow-x: hidden;
}

[data-testid="stAppViewContainer"]::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 230px;
    opacity: 0.22;
    background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 230" preserveAspectRatio="xMidYMin slice"><g fill="%23223352"><polygon points="60,230 1540,230 1480,160 1420,140 220,140 160,160"/><rect x="260" y="90" width="980" height="55"/><rect x="310" y="55" width="42" height="40"/><rect x="420" y="48" width="42" height="47"/><rect x="760" y="30" width="18" height="115"/><rect x="880" y="30" width="18" height="115"/><rect x="1000" y="42" width="42" height="53"/></g><g fill="%23f5c451" opacity="0.4"><circle cx="331" cy="72" r="5"/><circle cx="441" cy="68" r="5"/><circle cx="1021" cy="62" r="4"/></g><g fill="%232a3d5c" opacity="0.45"><polygon points="1260,230 1330,135 1395,155 1460,115 1560,230"/></g></svg>');
    background-repeat: no-repeat;
    background-position: center top;
    background-size: cover;
    pointer-events: none;
    z-index: 0;
}

.block-container {
    max-width: 1100px !important;
    margin: 0 auto !important;
    padding: 0 24px 60px !important;
    position: relative;
    z-index: 1;
}

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 110px 20px 40px;
}
.hero-eyebrow {
    font-family: 'Inter', sans-serif;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 4px;
    color: #f59e0b;
    text-transform: uppercase;
    margin-bottom: 18px;
}
.hero-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: clamp(42px, 6vw, 72px);
    font-weight: 800;
    line-height: 1.1;
    margin: 0 0 20px;
}
.hero-title, .hero-title * {
    color: #ffffff !important;
    text-shadow: 0 4px 24px rgba(0,0,0,0.6);
}
.hero-title .gold {
    color: #f59e0b !important;
}
.hero-sub {
    font-family: 'Inter', sans-serif;
    font-size: 16px;
    color: #94a3b8;
    max-width: 560px;
    margin: 0 auto;
    line-height: 1.7;
}

/* ── Card wrapper: style the real st.container() that follows our anchor div ── */
div[data-testid="stElementContainer"]:has(.card-anchor) + div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stElementContainer"]:has(.card-anchor) + div[data-testid="stLayoutWrapper"] {
    background: rgba(10, 20, 40, 0.78) !important;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 20px !important;
    box-shadow: 0 32px 80px rgba(0,0,0,0.5);
    padding: 36px !important;
    margin-top: 8px;
}
.card-anchor { display: none; }

/* ── Section label above inputs ── */
.field-label {
    font-family: 'Inter', sans-serif;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
    color: #94a3b8;
    text-transform: uppercase;
    margin-bottom: 6px;
}

/* ── Override Streamlit widget styles ── */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: rgba(15, 28, 55, 0.9) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {
    border-color: rgba(245,158,11,0.45) !important;
}

/* Select arrow & text */
div[data-baseweb="select"] span,
div[data-baseweb="select"] div[class*="ValueContainer"] {
    color: #e2e8f0 !important;
}

/* Number input */
input[type="number"] {
    color: #e2e8f0 !important;
    background: transparent !important;
}

/* Custom slider label row (label left, live value right) */
.slider-label-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-family: 'Inter', sans-serif;
    margin-bottom: 6px;
}
.slider-label-row span:first-child {
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.2px;
    color: #cbd5e1;
}
.slider-value {
    font-size: 13px;
    font-weight: 400;
    color: #64748b;
}

/* ── Slider: full restyle to match target (gold filled track, clean thumb) ── */
div[data-testid="stSlider"] { padding-top: 2px; }

/* Force-hide native slider label (we render our own label row above) */
div[data-testid="stSlider"] label[data-testid="stWidgetLabel"] {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
}

/* Hide default tick bar (min/max labels) and floating thumb value bubble */
div[data-testid="stSliderTickBar"] { display: none !important; }
div[data-testid="stSliderThumbValue"] { display: none !important; }

/* Track: BaseWeb renders an outer track div containing an inner filled-progress div */
div[data-baseweb="slider"] [style*="height: 0.25rem"] {
    background: rgba(255,255,255,0.12) !important;
}
div[data-baseweb="slider"] [role="slider"] ~ div[style*="height: 0.25rem"] {
    background: rgba(255,255,255,0.12) !important;
}
/* Generic catch-alls for BaseWeb track coloring (covers both fill + base) */
div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div {
    background: rgba(255,255,255,0.12) !important;
}
div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div {
    background: linear-gradient(90deg, #f59e0b, #d97706) !important;
}

/* Thumb */
div[data-testid="stSlider"] div[role="slider"] {
    background: #f59e0b !important;
    border: 3px solid #0f1c37 !important;
    box-shadow: 0 0 0 4px rgba(245,158,11,0.18) !important;
}

/* Number input */
input[type="number"] {
    color: #e2e8f0 !important;
    background: transparent !important;
}

/* Labels from streamlit */
label[data-testid="stWidgetLabel"] p {
    font-family: 'Inter', sans-serif !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    letter-spacing: 0.2px !important;
    color: #cbd5e1 !important;
    text-transform: none !important;
}

/* ── Result panel ── */
.result-panel {
    background: rgba(5, 14, 32, 0.85);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 32px 24px 28px;
    text-align: center;
    height: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
}
.result-eyebrow {
    font-family: 'Inter', sans-serif;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 3px;
    color: #64748b;
    text-transform: uppercase;
    margin-top: 8px;
}
.result-verdict {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 28px;
    font-weight: 800;
    margin: 0;
}
.result-sub {
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    color: #64748b;
    margin: 0;
}

/* ── Tip button (real Streamlit button) ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #f59e0b, #d97706) !important;
    color: #0a0e1a !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    padding: 10px 24px !important;
    border: none !important;
    letter-spacing: 0.3px !important;
    box-shadow: 0 4px 20px rgba(245,158,11,0.3) !important;
    transition: opacity 0.2s !important;
}
div[data-testid="stButton"] > button:hover {
    opacity: 0.88 !important;
    color: #0a0e1a !important;
    border: none !important;
}
div[data-testid="stButton"] > button:focus {
    box-shadow: 0 4px 20px rgba(245,158,11,0.3) !important;
}

/* ── Footer ── */
.footer-note {
    text-align: center;
    font-family: 'Inter', sans-serif;
    font-size: 11px;
    color: #334155;
    margin-top: 32px;
    line-height: 1.7;
}

/* ── Divider ── */
.gold-divider {
    border: none;
    border-top: 1px solid rgba(245,158,11,0.15);
    margin: 24px 0;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Hero
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">April 14, 1912 &nbsp;·&nbsp; North Atlantic</div>
    <div class="hero-title">Would you have <span class="gold">survived</span><br>the Titanic?</div>
    <p class="hero-sub">
        An interactive prediction powered by a logistic regression model trained
        on the real passenger manifest. Adjust the details — watch your odds shift in real time.
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Default / "3rd class" preset state
# ─────────────────────────────────────────────
if "preset_3rd" not in st.session_state:
    st.session_state.preset_3rd = False

# ─────────────────────────────────────────────
# Main card
# ─────────────────────────────────────────────
st.markdown('<div class="card-anchor"></div>', unsafe_allow_html=True)
card = st.container()

with card:
    left_col, right_col = st.columns([1.6, 1], gap="large")

    with left_col:
        # Row 1 — class & sex
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            pclass_map = {"1st Class": 1, "2nd Class": 2, "3rd Class": 3}
            pclass_label = st.selectbox(
                "Passenger Class",
                list(pclass_map.keys()),
                index=2 if st.session_state.preset_3rd else 0
            )
            pclass = pclass_map[pclass_label]

        with c2:
            sex_options = ["female", "male"]
            sex = st.selectbox(
                "Sex",
                sex_options,
                index=0
            )

        st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

        # Row 2 — age slider
        st.markdown(
            f'<div class="slider-label-row"><span>Age</span>'
            f'<span class="slider-value">{st.session_state.get("age_val", 28 if not st.session_state.preset_3rd else 24)} years</span></div>',
            unsafe_allow_html=True
        )
        age = st.slider(
            "Age",
            min_value=1,
            max_value=80,
            value=28 if not st.session_state.preset_3rd else 24,
            format="%d years",
            label_visibility="collapsed",
            key="age_val"
        )

        # Row 3 — fare slider
        st.markdown(
            f'<div class="slider-label-row"><span>Fare paid</span>'
            f'<span class="slider-value">£{st.session_state.get("fare_val", 75 if not st.session_state.preset_3rd else 8)}</span></div>',
            unsafe_allow_html=True
        )
        fare = st.slider(
            "Fare paid",
            min_value=0,
            max_value=512,
            value=75 if not st.session_state.preset_3rd else 8,
            format="£%d",
            label_visibility="collapsed",
            key="fare_val"
        )

        st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

        # Row 4 — sibsp & parch
        c3, c4 = st.columns(2, gap="medium")
        with c3:
            sibsp = st.number_input(
                "Siblings / Spouses aboard",
                min_value=0, max_value=10, value=0, step=1
            )
        with c4:
            parch = st.number_input(
                "Parents / Children aboard",
                min_value=0, max_value=10, value=0, step=1
            )

        st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

        # Row 5 — title & embarkation
        c5, c6 = st.columns(2, gap="medium")
        with c5:
            title_options = ["Mr", "Mrs", "Miss", "Master", "Rare"]
            title_val = st.selectbox(
                "Title",
                title_options,
                index=0
            )
        with c6:
            embark_map = {"Cherbourg (C)": "C", "Queenstown (Q)": "Q", "Southampton (S)": "S"}
            embark_label = st.selectbox(
                "Port of Embarkation",
                list(embark_map.keys()),
                index=2
            )
            embarked = embark_map[embark_label]

    with right_col:
        # Predict
        try:
            survival_prob = predict_survival(
                pclass, sex, age, sibsp, parch, fare, embarked, title_val
            )
        except Exception:
            survival_prob = 0.5

        gauge_svg, verdict_text, verdict_color = draw_gauge(survival_prob)

        tip_pclass   = 1 if pclass > 1 else 3
        tip_pclass_l = f"{tip_pclass}{'st' if tip_pclass == 1 else 'rd'}"
        tip_label    = f"Try a {tip_pclass_l}-class profile"

        st.markdown(
            f'<div class="result-panel">'
            f'{gauge_svg}'
            f'<div class="result-eyebrow">Predicted Outcome</div>'
            f'<p class="result-verdict" style="color:{verdict_color}">{verdict_text}</p>'
            f'<p class="result-sub">{int(round(survival_prob * 100))}% survival probability</p>'
            f'</div>',
            unsafe_allow_html=True
        )

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

        if st.button(tip_label, use_container_width=True):
            st.session_state.preset_3rd = not st.session_state.preset_3rd
            st.rerun()

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("""
<div class="footer-note">
    Model: Logistic Regression trained on the Titanic dataset with engineered features
    (FamilySize, IsAlone, Title, AgeGroup, FareGroup). Coefficients ported from the
    original scikit-learn model for live, in-browser inference.
</div>
""", unsafe_allow_html=True)

import streamlit as st
import pandas as pd
import pickle

# ----------------------------
# Load trained model
# ----------------------------
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

st.set_page_config(page_title="IPL Winning Probability Predictor", layout="centered")
st.set_page_config(page_title="IPL Winning Probability Predictor", layout="centered")

# --- custom CSS for a more attractive look ---
st.markdown(
    """
    <style>
    .stApp { background-color: #071428; }
    .header-title { color: #ffffff; font-size:32px; font-weight:700; margin:0; }
    .header-sub { color: #cfe8ff; margin-top:4px; margin-bottom:0; }
    .card-bg { background: rgba(255,255,255,0.03); padding:12px; border-radius:12px; }
    .team-badge { padding:6px 10px; border-radius:8px; color:#fff; font-weight:700; display:inline-block; margin-top:8px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# header with IPL logo and title
col_logo, col_title = st.columns([1, 4])
with col_logo:
    try:
        st.image('assets/ipl_logo.png', width=200)
    except Exception:
        st.write('IPL')
with col_title:
    st.markdown('<p class="header-title">🏏 IPL Winning Probability Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="header-sub">Predict the probability of <strong>Team 1</strong> winning an IPL match</p>', unsafe_allow_html=True)

# ----------------------------
# Load dataset for dropdowns
# ----------------------------
matches = pd.read_csv("matches.csv")
matches.columns = matches.columns.str.strip().str.lower()

teams = sorted(set(matches["team1"].unique()) | set(matches["team2"].unique()))
venues = sorted(matches["venue"].dropna().unique())
toss_decisions = sorted(matches["toss_decision"].dropna().astype(str).str.strip().unique())

# team colors (used for badges)
TEAM_COLORS = {
    'RCB': '#D71920',
    'DC': '#003366',
}

# ----------------------------
# User Inputs
# ----------------------------
st.subheader("Match Details")

team1 = st.selectbox("Select Team 1", teams)
team2 = st.selectbox("Select Team 2", teams)

venue = st.selectbox("Select Venue", venues)

toss_winner = st.selectbox("Toss Winner", [team1, team2])
toss_decision = st.selectbox("Toss Decision", toss_decisions)

# ----------------------------
# Prediction
# ----------------------------
# show selected team logos and colors
col_a, col_b = st.columns(2)
with col_a:
    t1_path = f"assets/{team1.replace(' ', '_')}.png"
    try:
        st.markdown('<div class="card-bg">', unsafe_allow_html=True)
        st.image(t1_path, width=160)
        c1 = TEAM_COLORS.get(team1, None)
        if c1:
            st.markdown(f'<div class="team-badge" style="background:{c1}">{team1}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="team-badge" style="background:#2b6cb0">{team1}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    except Exception:
        st.write(team1)
with col_b:
    t2_path = f"assets/{team2.replace(' ', '_')}.png"
    try:
        st.markdown('<div class="card-bg">', unsafe_allow_html=True)
        st.image(t2_path, width=160)
        c2 = TEAM_COLORS.get(team2, None)
        if c2:
            st.markdown(f'<div class="team-badge" style="background:{c2}">{team2}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="team-badge" style="background:#2b6cb0">{team2}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    except Exception:
        st.write(team2)

if st.button("Predict Winning Probability"):
    
    input_data = pd.DataFrame({
        "team1": [team1],
        "team2": [team2],
        "venue": [venue],
        "toss_winner": [toss_winner],
        "toss_decision": [toss_decision]
    })

    try:
        if hasattr(model, 'predict_proba'):
            probability = model.predict_proba(input_data)[0][1]
        else:
            pred = model.predict(input_data)[0]
            # if model.predict returns a class label, convert to probability-like value
            probability = float(pred)

        st.success(f"🏆 Winning Probability of **{team1}**: **{probability:.2%}**")
        st.info(f"🏆 Winning Probability of **{team2}**: **{1 - probability:.2%}**")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        raise

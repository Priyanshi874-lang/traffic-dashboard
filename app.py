import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="🚦 Smart Traffic AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("traffic_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Overall app */
.stApp { background-color: #0f1724; color: #e0eaff; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #1a2e42 100%);
    border-right: 1px solid #1f3a52;
}

/* Card boxes */
.metric-card {
    background: linear-gradient(135deg, #1a2e42, #1f3a52);
    border: 1px solid #00c2cb33;
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}

/* Predict button */
div.stButton > button {
    background: linear-gradient(135deg, #00c2cb, #0072ff);
    color: white;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 0.5px;
    border: none;
    border-radius: 12px;
    height: 3.2em;
    width: 100%;
    transition: opacity 0.2s;
}
div.stButton > button:hover { opacity: 0.88; }

/* Result banner */
.result-low    { background: linear-gradient(135deg,#1a3a2a,#1f4a30); border:1px solid #2ECC71; border-radius:16px; padding:28px; text-align:center; }
.result-medium { background: linear-gradient(135deg,#3a3010,#4a3e10); border:1px solid #F1C40F; border-radius:16px; padding:28px; text-align:center; }
.result-high   { background: linear-gradient(135deg,#3a1010,#4a1818); border:1px solid #E74C3C; border-radius:16px; padding:28px; text-align:center; }

.result-text { font-size: 2.4rem; font-weight: 800; margin: 0; }

/* Section headers */
.section-header {
    font-size: 1.05rem;
    font-weight: 700;
    color: #00c2cb;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-bottom: 12px;
    padding-bottom: 6px;
    border-bottom: 1px solid #1f3a52;
}

/* KPI numbers */
.kpi-box {
    background: #1a2e42;
    border: 1px solid #1f3a52;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}
.kpi-value { font-size: 1.9rem; font-weight: 800; color: #00c2cb; }
.kpi-label { font-size: 0.78rem; color: #8bafc4; text-transform: uppercase; letter-spacing: 0.8px; margin-top: 2px; }

/* Override default metric */
[data-testid="stMetric"] {
    background: #1a2e42;
    border: 1px solid #1f3a52;
    border-radius: 12px;
    padding: 14px 18px;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 10px 0 20px 0;'>
  <span style='font-size:2.6rem; font-weight:900; color:#ffffff; letter-spacing:-0.5px;'>
    🚦 Smart Traffic AI Dashboard
  </span>
  <p style='color:#8bafc4; margin-top:4px; font-size:1rem;'>
    Real-time traffic condition prediction powered by XGBoost
  </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ About")
    st.markdown("""
    This dashboard predicts urban traffic conditions using an XGBoost ML model trained on mobility data.

    **Traffic Classes:**
    - 🟢 **Low** — Free flow
    - 🟡 **Medium** — Moderate congestion  
    - 🔴 **High** — Heavy traffic

    **Model Performance:** ~0.84 F1 Score
    """)
    st.divider()
    st.markdown("### 🗂️ Quick Fill")
    preset = st.selectbox("Load a scenario", ["— Custom —", "Morning Rush Hour", "Late Night", "Rainy Afternoon"])

    if preset == "Morning Rush Hour":
        lat_def, lon_def = 19.07, 72.87
        vc_def, ts_def = 850, 18.0
        tl_def, wt_def, acc_def = "Red", "Clear", "Yes"
        sent_def, rd_def, pk_def = -0.3, 320, 5
        em_def, en_def = 85.0, 70.0
        hr_def, dy_def, mo_def = 9, 15, 6
    elif preset == "Late Night":
        lat_def, lon_def = 19.07, 72.87
        vc_def, ts_def = 60, 75.0
        tl_def, wt_def, acc_def = "Green", "Clear", "No"
        sent_def, rd_def, pk_def = 0.5, 20, 80
        em_def, en_def = 10.0, 12.0
        hr_def, dy_def, mo_def = 2, 15, 6
    elif preset == "Rainy Afternoon":
        lat_def, lon_def = 19.07, 72.87
        vc_def, ts_def = 500, 22.0
        tl_def, wt_def, acc_def = "Yellow", "Rainy", "No"
        sent_def, rd_def, pk_def = -0.1, 150, 20
        em_def, en_def = 55.0, 48.0
        hr_def, dy_def, mo_def = 15, 15, 8
    else:
        lat_def, lon_def = 19.07, 72.87
        vc_def, ts_def = 200, 45.0
        tl_def, wt_def, acc_def = "Green", "Clear", "No"
        sent_def, rd_def, pk_def = 0.0, 80, 40
        em_def, en_def = 30.0, 25.0
        hr_def, dy_def, mo_def = 12, 15, 6

# ── Input section ─────────────────────────────────────────────────────────────
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("<div class='section-header'>📍 Location & Volume</div>", unsafe_allow_html=True)
    with st.container():
        lc1, lc2 = st.columns(2)
        latitude  = lc1.number_input("Latitude",  value=lat_def, format="%.4f")
        longitude = lc2.number_input("Longitude", value=lon_def, format="%.4f")

    map_df = pd.DataFrame({"lat": [latitude], "lon": [longitude]})
    st.map(map_df, zoom=11, use_container_width=True)

    vc1, vc2 = st.columns(2)
    vehicle_count = vc1.number_input("🚗 Vehicle Count", min_value=0, value=vc_def)
    traffic_speed = vc2.number_input("💨 Traffic Speed (km/h)", min_value=0.0, value=ts_def)

    road_occupancy = st.slider("🛣️ Road Occupancy (%)", 0.0, 100.0, 50.0)

    st.markdown("<div class='section-header' style='margin-top:20px;'>⏰ Time</div>", unsafe_allow_html=True)
    tc1, tc2, tc3 = st.columns(3)
    hour  = tc1.slider("Hour",  0, 23, hr_def)
    day   = tc2.slider("Day",   1, 31, dy_def)
    month = tc3.slider("Month", 1, 12, mo_def)

with col2:
    st.markdown("<div class='section-header'>🚦 Traffic Conditions</div>", unsafe_allow_html=True)

    cc1, cc2 = st.columns(2)
    traffic_light_str = cc1.selectbox("🚥 Traffic Light", ["Red", "Yellow", "Green"],
                                       index=["Red","Yellow","Green"].index(tl_def))
    weather_str = cc2.selectbox("🌤️ Weather", ["Clear", "Rainy", "Foggy", "Snowy"],
                                 index=["Clear","Rainy","Foggy","Snowy"].index(wt_def))

    ac1, ac2 = st.columns(2)
    accident_str  = ac1.selectbox("🚨 Accident Report", ["No", "Yes"],
                                   index=["No","Yes"].index(acc_def))
    ride_demand   = ac2.number_input("🛵 Ride Demand", min_value=0, value=rd_def)

    sentiment     = st.slider("😐 Sentiment Score", -1.0, 1.0, sent_def, step=0.05)
    parking       = st.number_input("🅿️ Parking Availability (slots)", min_value=0, value=pk_def)

    st.markdown("<div class='section-header' style='margin-top:20px;'>⚡ Emissions & Energy</div>", unsafe_allow_html=True)
    ec1, ec2 = st.columns(2)
    emission = ec1.number_input("🌫️ Emission Level", value=em_def)
    energy   = ec2.number_input("🔋 Energy Consumption", value=en_def)

# ── Encode inputs ─────────────────────────────────────────────────────────────
traffic_light = {"Red": 0, "Yellow": 1, "Green": 2}[traffic_light_str]
weather       = {"Clear": 0, "Rainy": 1, "Foggy": 2, "Snowy": 3}[weather_str]
accident      = {"No": 0, "Yes": 1}[accident_str]

# ── Predict button ────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
predict_clicked = st.button("🚀 Predict Traffic Condition", use_container_width=True)

if predict_clicked:
    features = np.array([[
        latitude, longitude, vehicle_count, traffic_speed,
        road_occupancy,
        traffic_light, weather, accident, sentiment,
        ride_demand, parking, emission, energy,
        hour, day, month
    ]])

    prediction = model.predict(features)
    pred_class = int(prediction[0])

    # ── Result banner ─────────────────────────────────────────────────────────
    st.markdown("---")
    if pred_class == 0:
        st.markdown("""
        <div class='result-low'>
          <p class='result-text' style='color:#2ECC71;'>🟢 LOW TRAFFIC</p>
          <p style='color:#aee8c4; margin-top:6px; font-size:1.05rem;'>Roads are clear — free flow conditions. Estimated delay: minimal.</p>
        </div>""", unsafe_allow_html=True)
        level_color = "#2ECC71"
        level_label = "Low"
    elif pred_class == 1:
        st.markdown("""
        <div class='result-medium'>
          <p class='result-text' style='color:#F1C40F;'>🟡 MEDIUM TRAFFIC</p>
          <p style='color:#f0dc8a; margin-top:6px; font-size:1.05rem;'>Moderate congestion — expect some slowdowns. Plan extra time.</p>
        </div>""", unsafe_allow_html=True)
        level_color = "#F1C40F"
        level_label = "Medium"
    else:
        st.markdown("""
        <div class='result-high'>
          <p class='result-text' style='color:#E74C3C;'>🔴 HIGH TRAFFIC</p>
          <p style='color:#f0a0a0; margin-top:6px; font-size:1.05rem;'>Heavy congestion — significant delays expected. Consider alternate routes.</p>
        </div>""", unsafe_allow_html=True)
        level_color = "#E74C3C"
        level_label = "High"

    # ── KPI row ───────────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f"""<div class='kpi-box'><div class='kpi-value' style='color:{level_color};'>{level_label}</div><div class='kpi-label'>Traffic Level</div></div>""", unsafe_allow_html=True)
    k2.markdown(f"""<div class='kpi-box'><div class='kpi-value'>{vehicle_count}</div><div class='kpi-label'>Vehicle Count</div></div>""", unsafe_allow_html=True)
    k3.markdown(f"""<div class='kpi-box'><div class='kpi-value'>{traffic_speed:.0f}</div><div class='kpi-label'>Speed (km/h)</div></div>""", unsafe_allow_html=True)
    k4.markdown(f"""<div class='kpi-box'><div class='kpi-value'>{sentiment:+.2f}</div><div class='kpi-label'>Sentiment</div></div>""", unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    ch1, ch2 = st.columns(2)

    with ch1:
        st.markdown("<div class='section-header'>📊 Key Metrics</div>", unsafe_allow_html=True)
        chart_df = pd.DataFrame({
            "Metric": ["Vehicle Count", "Speed (km/h)", "Ride Demand", "Parking"],
            "Value":  [vehicle_count, traffic_speed, ride_demand, parking]
        })
        st.bar_chart(chart_df.set_index("Metric"), color="#00c2cb", use_container_width=True)

    with ch2:
        st.markdown("<div class='section-header'>🌍 Environmental Factors</div>", unsafe_allow_html=True)
        env_df = pd.DataFrame({
            "Factor": ["Emission", "Energy", "Sentiment×100"],
            "Value":  [emission, energy, sentiment * 100]
        })
        st.bar_chart(env_df.set_index("Factor"), color="#FFC857", use_container_width=True)

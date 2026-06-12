import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
 
# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Hydrogen Embrittlement Predictor",
    page_icon="🔬",
    layout="wide"
)
 
# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0D1117 0%, #161B22 50%, #0D1117 100%);
    }
    .section-header {
        font-size: 13px;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #58A6FF;
        margin-bottom: 16px;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(88,166,255,0.2);
    }
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #58A6FF, #3FB950, #58A6FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        padding: 20px 0 8px 0;
    }
    .subtitle {
        text-align: center;
        color: #8B949E;
        font-size: 1.1rem;
        font-weight: 500;
        margin-bottom: 32px;
        letter-spacing: 0.04em;
    }
    .metric-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .metric-label {
        font-size: 12px;
        color: #8B949E;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #E6EDF3;
    }
    .metric-unit {
        font-size: 0.9rem;
        color: #8B949E;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    label { color: #8B949E !important; font-size: 13px !important; }
    hr { border-color: rgba(255,255,255,0.08) !important; }
</style>
""", unsafe_allow_html=True)
 
# ── Load models ───────────────────────────────────────────────
base_path = os.path.dirname(os.path.abspath(__file__))
 
@st.cache_resource
def load_models():
    rf     = joblib.load(os.path.join(base_path, 'rf_model.pkl'))
    xgb    = joblib.load(os.path.join(base_path, 'xgb_model.pkl'))
    scaler = joblib.load(os.path.join(base_path, 'scaler.pkl'))
    return rf, xgb, scaler
 
rf_model, xgb_model, scaler = load_models()
 
# ── RMSE values from training ─────────────────────────────────
RF_RMSE  = 2.196
XGB_RMSE = 2.266
 
# ── Uniform Elongation mean — hidden from user ────────────────
UE_MEAN = 5.96
 
# ── Steel grade mapping ───────────────────────────────────────
STEEL_GRADES = {
    "X42": 1,
    "X52": 2,
    "X65": 3,
    "X70": 4,
    "X80": 5,
    "X100": 6,
    "X120": 7
}
 
# ── Title ─────────────────────────────────────────────────────
st.markdown(
    '<div class="main-title">Hydrogen Embrittlement Predictor</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">In Pipeline Steels</div>',
    unsafe_allow_html=True
)
st.divider()
 
# ── Input form ────────────────────────────────────────────────
st.subheader("Enter Pipeline Conditions")
 
col1, col2, col3 = st.columns(3)
 
with col1:
    st.markdown(
        '<div class="section-header">Material Properties</div>',
        unsafe_allow_html=True
    )
    steel_grade_name = st.selectbox(
        "Steel Grade",
        options=list(STEEL_GRADES.keys()),
        index=3   # default: X70
    )
    steel = STEEL_GRADES[steel_grade_name]
 
    ys = st.number_input(
        "Yield Strength (MPa)",
        min_value=300.0, max_value=900.0,
        value=530.0, step=1.0
    )
    uts = st.number_input(
        "UTS (MPa)",
        min_value=300.0, max_value=1000.0,
        value=620.0, step=1.0
    )
 
with col2:
    st.markdown(
        '<div class="section-header">Environmental Conditions</div>',
        unsafe_allow_html=True
    )
    pressure = st.number_input(
        "Total Gas Pressure (MPa)",
        min_value=0.0, max_value=300.0,
        value=100.0, step=1.0
    )
    blending = st.number_input(
        "H₂ Blending (%)",
        min_value=0.0, max_value=100.0,
        value=20.0, step=1.0
    )
    temperature = st.number_input(
        "Temperature (K)",
        min_value=200.0, max_value=500.0,
        value=298.0, step=1.0
    )
 
with col3:
    st.markdown(
        '<div class="section-header">Test Conditions</div>',
        unsafe_allow_html=True
    )
    test_condition = st.selectbox(
        "Test Condition",
        options=[1, 2],
        format_func=lambda x: "In-situ" if x == 1 else "Ex-situ"
    )
    # Pre-Charging in minutes — converted to seconds for model
    pre_charging_min = st.number_input(
        "Pre-Charging (min)",
        min_value=0.0, max_value=1000.0,
        value=0.0, step=1.0
    )
    pre_charging = pre_charging_min * 60   # seconds for model
 
    # Charging Time in minutes
    charging_time = st.number_input(
        "Charging Time (min)",
        min_value=0.0, max_value=200000.0,
        value=50.0, step=1.0
    )
    strain_rate = st.number_input(
        "Strain Rate",
        min_value=0.000001, max_value=0.01,
        value=0.00007, step=0.000001,
        format="%.6f"
    )
    diameter = st.number_input(
        "Diameter (mm)",
        min_value=1.0, max_value=20.0,
        value=6.0, step=0.5
    )
 
st.divider()
 
# ── Predict button ────────────────────────────────────────────
if st.button(
    "⚡  Predict Total Elongation",
    type="primary",
    use_container_width=True
):
    # Build input — UE_MEAN passed silently
    input_data = pd.DataFrame([[
        steel, pressure, blending, pre_charging,
        charging_time, temperature, strain_rate,
        ys, uts, UE_MEAN, diameter, test_condition
    ]], columns=[
        'Steel', 'Toatal Gas Pressure', 'Extent Of H Blending',
        'Pre-Charging', 'Charging Time', 'Temperature',
        'Strain Rate', 'YS', 'UTS', 'Unifrom Elongation',
        'Diameter', 'Test Condition'
    ])
 
    input_scaled = scaler.transform(input_data)
    rf_pred      = rf_model.predict(input_scaled)[0]
    xgb_pred     = xgb_model.predict(input_scaled)[0]
    avg_pred     = (rf_pred + xgb_pred) / 2
    diff         = abs(rf_pred - xgb_pred)
    avg_rmse     = (RF_RMSE + XGB_RMSE) / 2
 
    # ── Main prediction cards ─────────────────────────────────
    st.markdown("### Prediction Results")
 
    m1, m2, m3, m4 = st.columns(4)
 
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Random Forest</div>
            <div class="metric-value" style="color:#3FB950">
                {rf_pred:.2f}
            </div>
            <div class="metric-unit">% Total Elongation</div>
        </div>
        """, unsafe_allow_html=True)
 
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">XGBoost</div>
            <div class="metric-value" style="color:#58A6FF">
                {xgb_pred:.2f}
            </div>
            <div class="metric-unit">% Total Elongation</div>
        </div>
        """, unsafe_allow_html=True)
 
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Average Prediction</div>
            <div class="metric-value" style="color:#E6EDF3">
                {avg_pred:.2f}
            </div>
            <div class="metric-unit">% Total Elongation</div>
        </div>
        """, unsafe_allow_html=True)
 
    with m4:
        diff_color = (
            '#3FB950' if diff < 1
            else '#D29922' if diff < 2
            else '#F85149'
        )
        diff_label = (
            'Excellent' if diff < 1
            else 'Good' if diff < 2
            else 'Moderate'
        )
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Model Agreement</div>
            <div class="metric-value" style="color:{diff_color}">
                {diff:.2f}
            </div>
            <div class="metric-unit">
                % difference · {diff_label}
            </div>
        </div>
        """, unsafe_allow_html=True)
 
    st.markdown("<br>", unsafe_allow_html=True)
 
    # ── Error / uncertainty cards ─────────────────────────────
    st.markdown("### Prediction Uncertainty (± RMSE)")
 
    e1, e2, e3 = st.columns(3)
 
    with e1:
        st.markdown(f"""
        <div style="
            background:rgba(63,185,80,0.08);
            border:1px solid rgba(63,185,80,0.25);
            border-radius:12px;
            padding:16px 20px;
            text-align:center;
        ">
            <div style="font-size:11px;color:#8B949E;
                text-transform:uppercase;letter-spacing:0.08em;
                margin-bottom:6px">Random Forest Error</div>
            <div style="font-size:1.6rem;font-weight:700;
                color:#3FB950">± {RF_RMSE:.3f}%</div>
            <div style="font-size:11px;color:#8B949E;
                margin-top:4px">RMSE from training</div>
            <div style="font-size:12px;color:#8B949E;
                margin-top:8px">Prediction range:<br>
                <span style="color:#3FB950;font-weight:600">
                    {rf_pred - RF_RMSE:.2f}%
                    —
                    {rf_pred + RF_RMSE:.2f}%
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
 
    with e2:
        st.markdown(f"""
        <div style="
            background:rgba(88,166,255,0.08);
            border:1px solid rgba(88,166,255,0.25);
            border-radius:12px;
            padding:16px 20px;
            text-align:center;
        ">
            <div style="font-size:11px;color:#8B949E;
                text-transform:uppercase;letter-spacing:0.08em;
                margin-bottom:6px">XGBoost Error</div>
            <div style="font-size:1.6rem;font-weight:700;
                color:#58A6FF">± {XGB_RMSE:.3f}%</div>
            <div style="font-size:11px;color:#8B949E;
                margin-top:4px">RMSE from training</div>
            <div style="font-size:12px;color:#8B949E;
                margin-top:8px">Prediction range:<br>
                <span style="color:#58A6FF;font-weight:600">
                    {xgb_pred - XGB_RMSE:.2f}%
                    —
                    {xgb_pred + XGB_RMSE:.2f}%
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
 
    with e3:
        st.markdown(f"""
        <div style="
            background:rgba(255,255,255,0.04);
            border:1px solid rgba(255,255,255,0.1);
            border-radius:12px;
            padding:16px 20px;
            text-align:center;
        ">
            <div style="font-size:11px;color:#8B949E;
                text-transform:uppercase;letter-spacing:0.08em;
                margin-bottom:6px">Average Error</div>
            <div style="font-size:1.6rem;font-weight:700;
                color:#E6EDF3">± {avg_rmse:.3f}%</div>
            <div style="font-size:11px;color:#8B949E;
                margin-top:4px">RMSE from training</div>
            <div style="font-size:12px;color:#8B949E;
                margin-top:8px">Prediction range:<br>
                <span style="color:#E6EDF3;font-weight:600">
                    {avg_pred - avg_rmse:.2f}%
                    —
                    {avg_pred + avg_rmse:.2f}%
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
 
    st.markdown("<br>", unsafe_allow_html=True)
 
    # ── Values + Graph side by side ───────────────────────────
    left_col, right_col = st.columns([1, 2])
 
    with left_col:
        st.markdown("### Model Values")
        st.markdown(f"""
        <div style="
            background:rgba(63,185,80,0.08);
            border:1px solid rgba(63,185,80,0.25);
            border-radius:12px;padding:18px 20px;
            margin-bottom:12px;">
            <div style="font-size:11px;color:#8B949E;
                text-transform:uppercase;letter-spacing:0.08em;
                margin-bottom:6px">Random Forest</div>
            <div style="font-size:2rem;font-weight:700;
                color:#3FB950">{rf_pred:.2f}
                <span style="font-size:1rem;color:#8B949E"> %</span>
            </div>
            <div style="font-size:11px;color:#8B949E;
                margin-top:4px">Total Elongation</div>
        </div>
 
        <div style="
            background:rgba(88,166,255,0.08);
            border:1px solid rgba(88,166,255,0.25);
            border-radius:12px;padding:18px 20px;
            margin-bottom:12px;">
            <div style="font-size:11px;color:#8B949E;
                text-transform:uppercase;letter-spacing:0.08em;
                margin-bottom:6px">XGBoost</div>
            <div style="font-size:2rem;font-weight:700;
                color:#58A6FF">{xgb_pred:.2f}
                <span style="font-size:1rem;color:#8B949E"> %</span>
            </div>
            <div style="font-size:11px;color:#8B949E;
                margin-top:4px">Total Elongation</div>
        </div>
 
        <div style="
            background:rgba(255,255,255,0.04);
            border:1px solid rgba(255,255,255,0.1);
            border-radius:12px;padding:18px 20px;">
            <div style="font-size:11px;color:#8B949E;
                text-transform:uppercase;letter-spacing:0.08em;
                margin-bottom:6px">Average</div>
            <div style="font-size:2rem;font-weight:700;
                color:#E6EDF3">{avg_pred:.2f}
                <span style="font-size:1rem;color:#8B949E"> %</span>
            </div>
            <div style="font-size:11px;color:#8B949E;
                margin-top:4px">Total Elongation</div>
        </div>
        """, unsafe_allow_html=True)
 
    with right_col:
        st.markdown("### RF vs XGBoost Comparison")
 
        fig, ax = plt.subplots(figsize=(6, 3.5))
        fig.patch.set_facecolor('#161B22')
        ax.set_facecolor('#0D1117')
 
        models     = ['Random\nForest', 'XGBoost', 'Average']
        values     = [rf_pred, xgb_pred, avg_pred]
        bar_colors = ['#3FB950', '#58A6FF', '#E6EDF3']
        errors     = [RF_RMSE, XGB_RMSE, avg_rmse]
 
        for i, (val, color, err) in enumerate(
            zip(values, bar_colors, errors)
        ):
            ax.bar(i, val,
                   color=color,
                   edgecolor='none',
                   width=0.4,
                   alpha=0.85,
                   zorder=3)
            ax.errorbar(
                i, val,
                yerr=err,
                fmt='none',
                color='white',
                capsize=6,
                capthick=1.5,
                elinewidth=1.5,
                zorder=4
            )
            ax.text(
                i,
                val + err + 0.3,
                f'{val:.2f}%',
                ha='center', va='bottom',
                fontsize=10, fontweight='bold',
                color='white', zorder=5
            )
 
        ax.set_xticks(range(3))
        ax.set_xticklabels(
            models,
            fontsize=10, color='#8B949E'
        )
        ax.set_ylabel(
            'Total Elongation (%)',
            fontsize=10, color='#8B949E'
        )
        ax.set_title(
            'Prediction with Error Bars (± RMSE)',
            fontsize=11, color='#E6EDF3', pad=10
        )
        ax.set_ylim(
            0,
            max(values) + max(errors) + 3
        )
        ax.tick_params(colors='#8B949E', labelsize=9)
        ax.yaxis.grid(
            True, color='#21262D',
            linewidth=0.8, zorder=0
        )
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color('#21262D')
 
        st.pyplot(fig)
        plt.close()
 
 
#         #run the app 
#         cd "C:\Users\Asus\Downloads\IIT R FINAL PROJECT FOLDER"
# streamlit run app.py
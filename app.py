import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page configuration for a sleek dashboard view
st.set_page_config(
    page_title="FinGuard AI | Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished typography, spacing, and structural design
st.markdown("""
    <style>
    .reportview-container { background: #fdfdfd; }
    div.stButton > button:first-child {
        background-color: #2b5797;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        width: 100%;
    }
    .metric-container {
        background-color: #ffffff;
        border: 1px solid #e6e9ef;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    </style>
""", unsafe_allow_html=True)

# Cache assets so they load once and stay fast
@st.cache_resource
def load_ml_assets():
    try:
        lr = joblib.load('logistic_regression_model.pkl')
        rf = joblib.load('random_forest_model.pkl')
        iso = joblib.load('isolation_forest_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return lr, rf, iso, scaler
    except FileNotFoundError as e:
        st.error(f"⚠️ Missing Asset File: {e.filename}. Please verify your .pkl files are saved in this directory.")
        return None, None, None, None

lr_model, rf_model, iso_forest, scaler = load_ml_assets()

# --- SIDEBAR CONTROL PANEL ---
st.sidebar.image("https://img.icons8.com/fluent/100/000000/shield.png", width=80)
st.sidebar.title("FinGuard Core Panel")
st.sidebar.markdown("Configure testing scenarios and alternate backend engines dynamically.")
st.sidebar.markdown("---")

# Model Selection Menu (All 3 Models Present)
st.sidebar.subheader("🧠 Model Core Engine")
selected_engine = st.sidebar.selectbox(
    "Select Target Algorithm:",
    ["Random Forest Classifier", "Logistic Regression", "Isolation Forest Anomaly Engine"]
)

# UI Profiles for Seamless Demo Testing
st.sidebar.subheader("🔮 Data Simulation Presets")
scenario_preset = st.sidebar.radio(
    "Choose Input Strategy:",
    ["Manual Adjustment", "Clear/Legitimate Transaction", "Suspicious/High-Risk Pattern"]
)

# Preset Configuration Values
if scenario_preset == "Clear/Legitimate Transaction":
    default_amount = 32.50
    default_time = 45000.0
    v_defaults = [np.random.normal(0, 0.4) for _ in range(28)]
elif scenario_preset == "Suspicious/High-Risk Pattern":
    default_amount = 4500.00
    default_time = 165000.0
    # Extreme distribution offsets mimicking PCA deviations common to fraud clusters
    v_defaults = [3.1 if i % 4 == 0 else -2.5 if i % 7 == 0 else np.random.normal(0, 0.7) for i in range(28)]
else:
    default_amount = 120.00
    default_time = 80000.0
    v_defaults = [0.0] * 28


# --- MAIN INTERACTION INTERFACE ---
st.title("🛡️ AI-Powered Credit Card Fraud Detection System")
st.markdown("An advanced multi-algorithmic security interface analyzing anonymized transaction signatures via real-time statistical inference.")
st.markdown("---")

if lr_model is None:
    st.stop() # Freeze application frame safely if pipeline dependencies fail to populate

# Establish functional layout tabs for a streamlined UI workflow
tab1, tab2 = st.tabs(["📝 Transaction Profiler & Inference", "📊 Model Design Documentation"])

with tab1:
    st.subheader("📥 Feature Stream Entry Vector")
    st.markdown("Modify the transaction parameters below. Use the side panel presets to test instantly.")
    
    # Core transactional entry inputs
    col_a, col_b = st.columns(2)
    with col_a:
        amount_input = st.number_input("Transaction Value Amount ($)", min_value=0.0, value=float(default_amount), step=10.00, format="%.2f")
    with col_b:
        time_input = st.number_input("Time Elapsed Sequence (Seconds)", min_value=0.0, value=float(default_time), step=100.0)

    # Secondary Features: Encapsulating the 28 PCA Components neatly inside an expander
    with st.expander("⚙️ Advanced Anonymized Features (V1 - V28 PCA Vectors)"):
        st.info("Features V1 to V28 reflect structural variance projections processed through Principal Component Analysis to preserve consumer privacy.")
        v_features = []
        quad_cols = st.columns(4)
        for idx in range(28):
            with quad_cols[idx % 4]:
                val = st.number_input(f"Component V{idx+1}", value=float(v_defaults[idx]), step=0.1, key=f"vector_v{idx}")
                v_features.append(val)

    # Real-Time Processing Trigger Button
    st.markdown("---")
    if st.button("🔍 Run Fraud Verification Check"):
        
        # Pipeline Data Transformation Match-up
        scaled_amt_vector = scaler.transform(np.array([[amount_input]]))[0][0]
        scaled_time_vector = scaler.transform(np.array([[time_input]]))[0][0]
        
        ordered_columns = [f'V{i}' for i in range(1, 29)] + ['scaled_amount', 'scaled_time']
        inference_payload = pd.DataFrame([v_features + [scaled_amt_vector, scaled_time_vector]], columns=ordered_columns)

        # Execution Logic Path Matching Selection
        prediction_flag = 0
        confidence_metric = None

        if selected_engine == "Random Forest Classifier":
            prediction_flag = rf_model.predict(inference_payload)[0]
            confidence_metric = rf_model.predict_proba(inference_payload)[0][1]
            
        elif selected_engine == "Logistic Regression":
            prediction_flag = lr_model.predict(inference_payload)[0]
            confidence_metric = lr_model.predict_proba(inference_payload)[0][1]
            
        elif selected_engine == "Isolation Forest Anomaly Engine":
            raw_anomaly_flag = iso_forest.predict(inference_payload)[0]
            prediction_flag = 1 if raw_anomaly_flag == -1 else 0

        # --- DIAGNOSTIC EVALUATION SCREEN ---
        st.subheader("📊 Evaluation Risk Summary")
        
        metric_col1, metric_col2 = st.columns([3, 1])
        
        with metric_col1:
            if prediction_flag == 1:
                st.error("🚨 **HIGH RISK DETECTED:** This transaction exhibits anomalous properties consistent with known fraudulent vector trends. Hold processing immediately.")
            else:
                st.success("✅ **TRANSACTION CLEAR:** The evaluation profile indicates a standard transaction behavior pattern. Approved.")
                
        with metric_col2:
            st.markdown('<div class="metric-container">', unsafe_allow_html=True)
            if confidence_metric is not None:
                st.metric(label="Calculated Risk Probability", value=f"{confidence_metric * 100:.2f}%")
            else:
                st.metric(label="Inference State", value="Anomaly Flagged" if prediction_flag == 1 else "Normal Signature")
            st.markdown('</div>', unsafe_allow_html=True)

        # Structural Payload Breakdown for Tech Auditing
        with st.expander("📝 Structural Data Payload Breakdown"):
            st.json({
                "Selected Backend Engine": selected_engine,
                "Base Transaction Value": f"${amount_input:.2f}",
                "Internal Scaled Deviation Parameter": scaled_amt_vector,
                "System Classification Index Code": int(prediction_flag)
            })

with tab2:
    st.subheader("📚 Architectural Breakdown")
    st.markdown("""
    This analytics platform runs on three distinct architectural methodologies to identify patterns within highly imbalanced financial datasets:
    
    1. **Logistic Regression** * **Role:** Establishes a clear probabilistic baseline boundary across structural components. Optimized with adjusted class weights to penalize missed fraud occurrences.
    
    2. **Random Forest Classifier** * **Role:** Employs an ensemble framework of decision trees constructed over randomized subspace configurations. Highly resilient to variance fluctuations and expert at handling subtle non-linear fraud signatures.
    
    3. **Isolation Forest Engine** * **Role:** An unsupervised anomaly model that isolates exceptional outliers by recursively partitioning random feature cut-points. It identifies fraud patterns without requiring prior labeling.
    """)
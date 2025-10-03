# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import lightkurve as lk
from lightkurve.periodogram import BoxLeastSquares
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# --- Page Configuration ---
st.set_page_config(
    page_title="AstroVeritas",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling for a Professional, Planet-Inspired Look ---
st.markdown("""
<style>
    /* Main Background & Font */
    body {
        color: #e0e0e0;
    }
    .stApp {
        background-color: #0c0e18; /* Deep cosmic blue */
        background-image: url("https://www.transparenttextures.com/patterns/stardust.png");
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: rgba(15, 18, 32, 0.8);
        border-right: 1px solid #2a2a50;
    }
    .st-emotion-cache-16txtl3 { /* Sidebar content container */
        padding-top: 2rem;
    }

    /* Button Styling */
    .stButton>button {
        border-radius: 50px;
        border: 2px solid #505080;
        background-image: linear-gradient(to right, #4a4a80, #6a6ab0);
        color: white;
        transition: all 0.3s ease-in-out;
        padding: 10px 25px;
        font-weight: bold;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0px 0px 20px rgba(150, 150, 255, 0.6);
        border-color: #8a8aff;
    }

    /* Custom Expander for Results */
    .st-expander {
        border: 1px solid #3a3a60;
        border-radius: 15px;
        background-color: rgba(25, 28, 45, 0.7);
    }
    .st-expander header {
        font-size: 1.2rem;
        font-weight: bold;
    }

    /* Metric Label Styling */
    .st-emotion-cache-1wivap2 {
        font-size: 1.1rem;
        color: #a0a0c0; /* Softer label color */
    }
</style>
""", unsafe_allow_html=True)

# Set Matplotlib style for plots
plt.style.use('dark_background')

# --- Model and Data Loading ---
@st.cache_data
def load_data():
    clf_loaded = joblib.load("vetting_lightgbm.pkl")
    df = pd.read_csv("TOI_2025.02.03_06.18.31.csv", skiprows=69)
    df.columns = df.columns.str.strip()
    label_map = {"CP": 1, "PC": 1, "KP": 1, "FP": 0}
    df['label'] = df['tfopwg_disp'].map(label_map)
    df = df.dropna(subset=['label'])
    return clf_loaded, df

clf_loaded, df = load_data()

# --- Feature Extraction ---
@st.cache_data
def extract_features(time_tuple, flux_tuple):
    time, flux = np.array(time_tuple), np.array(flux_tuple)
    try:
        bls = BoxLeastSquares(time, flux)
        results = bls.autopower(0.05)
        idx = np.argmax(results.power)
        p, depth, dur, power = results.period[idx], results.depth[idx], results.duration[idx], results.power[idx]
        snr = depth / (np.std(flux) + 1e-9)
        mean, std, rng = np.mean(flux), np.std(flux), np.max(flux) - np.min(flux)
        skew, kurt = np.mean((flux - mean)**3) / (std**3), np.mean((flux - mean)**4) / (std**4)
        return [p, depth, dur, power, snr, mean, std, rng, skew, kurt]
    except Exception: return None

# --- UI Sidebar ---
with st.sidebar:
    st.title("🪐 AstroVeritas")
    st.caption("_Finding truth in the cosmos_")
    st.markdown("---")
    
    st.header("Control Panel")
    tic_input = st.text_input("Enter TIC IDs", placeholder="e.g., 257060897, 307722192")
    run_button = st.button("Validate Candidates", use_container_width=True)

# --- Main Page ---
st.title("Exoplanet Candidate Validation")

# --- UPDATED TEXT ---
st.markdown("Enter a TIC ID to analyze TESS lightcurve data and predict exoplanet candidates using machine learning. Our trained LightGBM model extracts features and provides probability scores for planet detection.")
st.markdown("---")

# --- Main Logic ---
if run_button and tic_input:
    tic_ids = [int(t.strip()) for t in tic_input.split(",") if t.strip().isdigit()]
    X_demo, names, true_labels = [], [], []

    with st.spinner("Querying TESS database... Processing lightcurves..."):
        for tic_id in tic_ids:
            label_row = df[df['tid'] == tic_id]
            if label_row.empty:
                st.warning(f"TIC {tic_id} not found in ground truth data.")
                continue
            label = label_row['label'].values[0]
            try:
                search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC", cadence="short")
                lc = search.download().remove_nans().normalize()
                feats = extract_features(tuple(lc.time.value), tuple(lc.flux.value))
                if feats:
                    X_demo.append(feats)
                    names.append(f"TIC {tic_id}")
                    true_labels.append(label)
            except Exception as e:
                st.error(f"Could not retrieve or process data for TIC {tic_id}: {e}")

    # --- Display Results ---
    if X_demo:
        X_demo = np.array(X_demo)
        true_labels = np.array(true_labels)
        pred_probs = clf_loaded.predict_proba(X_demo)[:, 1]
        
        if any(p > 0.5 for p in pred_probs):
            st.success("Planet Candidate found successfully!")

        st.header("Validation Results")
        for i, (name, prob, label) in enumerate(zip(names, pred_probs, true_labels)):
            expander_title = f"**{name}** — Prediction: **{'Likely Planet' if prob > 0.5 else 'Likely False Positive'}** ({prob:.1%})"
            
            with st.expander(expander_title, expanded=True):
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.metric("Planet Probability Score", f"{prob:.2%}")
                    st.write(f"**Archive Label:** {'Planet' if label == 1 else 'Not a Planet'}")
                with col2:
                    search = lk.search_lightcurve(name, mission="TESS", author="SPOC", cadence="short")
                    lc = search.download().remove_nans().normalize()
                    period = X_demo[i][0]
                    fig, ax = plt.subplots()
                    lc.fold(period).scatter(ax=ax, s=5, alpha=0.8, color="#6a6ab0")
                    ax.set_title(f"Folded Lightcurve for {name}", color="white")
                    ax.tick_params(colors='gray')
                    st.pyplot(fig)
        
        st.header("Model Performance Deep Dive")
        tab1, tab2 = st.tabs(["Feature Importance", "ROC Curve"])
        with tab1:
            feature_names = ['period', 'depth', 'duration', 'power', 'snr', 'mean', 'std', 'rng', 'skew', 'kurt']
            importances = clf_loaded.feature_importances_
            feature_imp = pd.Series(importances, index=feature_names).sort_values()
            fig_imp, ax_imp = plt.subplots()
            feature_imp.plot(kind='barh', ax=ax_imp, color="#6a6ab0")
            ax_imp.set_title("Key Drivers of Prediction")
            st.pyplot(fig_imp)
        with tab2:
            fpr, tpr, _ = roc_curve(true_labels, pred_probs)
            auc = roc_auc_score(true_labels, pred_probs)
            fig_roc, ax_roc = plt.subplots()
            ax_roc.plot(fpr, tpr, label=f"AUC = {auc:.2f}", color="#6a6ab0")
            ax_roc.plot([0, 1], [0, 1], color='red', linestyle='--')
            ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
            ax_roc.legend(loc="lower right")
            st.pyplot(fig_roc)

elif run_button and not tic_input:
    st.warning("Please enter at least one TIC ID to validate.")
else:
    st.info("Enter TIC IDs in the sidebar control panel to begin.")
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from clean_data import load_and_clean, FEATURE_COLUMNS

st.set_page_config(
    page_title="FinVerse | Loan Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ----------------------------------------------------------------------- #
# Global styling — professional, finance-grade look
# ----------------------------------------------------------------------- #
PRIMARY = "#1E40AF"      # deep blue
PRIMARY_DARK = "#0F2557"
ACCENT = "#C99A2E"       # muted gold
POSITIVE = "#0F9D58"
NEGATIVE = "#D93025"
INK = "#111827"
MUTED = "#5B6472"
CARD_BG = "#FFFFFF"
CARD_BORDER = "#E5E8EF"
PAGE_BG = "#F6F7FA"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, sans-serif;
}}

#MainMenu, footer, header {{ visibility: hidden; }}

[data-testid="collapsedControl"] {{
    visibility: visible !important;
    display: block !important;
}}

section[data-testid="stSidebar"] {{
    transform: none !important;
    visibility: visible !important;
    min-width: 256px !important;
    max-width: 256px !important;
}}
.stApp {{ background-color: {PAGE_BG}; }}
.block-container {{ padding-top: 2rem; max-width: 1200px; }}

/* Top brand bar */
.brand-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px 28px;
    background: linear-gradient(135deg, {PRIMARY_DARK} 0%, {PRIMARY} 100%);
    border-radius: 14px;
    margin-bottom: 28px;
    box-shadow: 0 4px 18px rgba(15, 37, 87, 0.18);
}}
.brand-bar h1 {{
    color: white; font-size: 22px; font-weight: 700; margin: 0;
    display: flex; align-items: center; gap: 10px;
}}
.brand-bar p {{
    color: rgba(255,255,255,0.75); font-size: 13px; margin: 2px 0 0 0; font-weight: 400;
}}
.brand-badge {{
    background: rgba(255,255,255,0.14);
    color: white; font-size: 12px; font-weight: 600;
    padding: 6px 14px; border-radius: 20px; letter-spacing: 0.3px;
    border: 1px solid rgba(255,255,255,0.25);
}}

/* KPI cards */
.kpi-card {{
    background: {CARD_BG};
    border: 1px solid {CARD_BORDER};
    border-radius: 14px;
    padding: 20px 22px;
    box-shadow: 0 1px 3px rgba(16, 24, 40, 0.04);
    height: 100%;
}}
.kpi-label {{
    color: {MUTED}; font-size: 12.5px; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.6px; margin: 0 0 8px 0;
}}
.kpi-value {{
    color: {INK}; font-size: 30px; font-weight: 800; margin: 0; line-height: 1.1;
}}
.kpi-sub {{ color: {MUTED}; font-size: 12.5px; margin-top: 6px; }}

/* Section headers */
.section-title {{
    color: {INK}; font-size: 19px; font-weight: 700; margin: 6px 0 14px 0;
    border-left: 4px solid {PRIMARY}; padding-left: 10px;
}}

/* Prediction result cards */
.result-card {{
    border-radius: 14px; padding: 28px; text-align: center;
    border: 1px solid;
}}
.result-approve {{ background: #ECFDF3; border-color: {POSITIVE}; }}
.result-reject {{ background: #FEF2F2; border-color: {NEGATIVE}; }}
.result-card h2 {{ margin: 0 0 6px 0; font-size: 24px; }}
.result-approve h2 {{ color: {POSITIVE}; }}
.result-reject h2 {{ color: {NEGATIVE}; }}
.result-card p {{ color: {MUTED}; margin: 0; font-size: 14px; }}

/* Info banner */
.info-banner {{
    background: #EFF4FF; border: 1px solid #C7D7FE; border-radius: 10px;
    padding: 12px 16px; color: {PRIMARY_DARK}; font-size: 13.5px; margin-bottom: 18px;
}}

.footer-note {{
    color: {MUTED}; font-size: 12px; text-align: center; margin-top: 40px;
    padding-top: 16px; border-top: 1px solid {CARD_BORDER};
}}

[data-testid="stSidebar"] {{
    background: {PRIMARY_DARK};
}}
[data-testid="stSidebar"] * {{ color: #E5E9F5 !important; }}
[data-testid="stSidebar"] .stRadio label {{ font-size: 14px; }}

/* Force light rendering for native form controls so the browser doesn't
   override them with OS/browser dark-mode styling */
:root {{ color-scheme: light only; }}

/* Form card wrapper */
[data-testid="stForm"] {{
    background: {CARD_BG};
    border: 1px solid {CARD_BORDER};
    border-radius: 14px;
    padding: 28px 28px 20px 28px;
    box-shadow: 0 1px 3px rgba(16, 24, 40, 0.04);
}}

/* Field labels — make them clearly visible */
[data-testid="stForm"] label, [data-testid="stWidgetLabel"] p {{
    color: {INK} !important;
    font-weight: 600 !important;
    font-size: 13.5px !important;
}}

/* Number inputs, select boxes, text inputs */
[data-testid="stForm"] input,
[data-testid="stForm"] .stNumberInput input,
[data-testid="stForm"] div[data-baseweb="select"] > div {{
    background-color: #FBFCFE !important;
    color: {INK} !important;
    border: 1px solid #CBD3E1 !important;
    border-radius: 8px !important;
}}
[data-testid="stForm"] div[data-baseweb="select"] span {{ color: {INK} !important; }}

/* +/- step buttons on number inputs */
[data-testid="stForm"] button[kind="secondary"] {{
    background-color: #FBFCFE !important;
    color: {INK} !important;
    border: 1px solid #CBD3E1 !important;
}}

/* Slider */
[data-testid="stForm"] [data-testid="stSlider"] {{ padding-top: 4px; }}
[data-testid="stForm"] [data-testid="stTickBarMin"],
[data-testid="stForm"] [data-testid="stTickBarMax"] {{ color: {MUTED} !important; }}

/* Submit button */
[data-testid="stForm"] button[kind="primaryFormSubmit"],
[data-testid="stForm"] button[data-testid="stBaseButton-secondaryFormSubmit"] {{
    background: {PRIMARY} !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 10px 0 !important;
}}
</style>
""", unsafe_allow_html=True)


def kpi_card(label, value, sub=""):
    return f"""<div class='kpi-card'><p class='kpi-label'>{label}</p>
    <p class='kpi-value'>{value}</p><p class='kpi-sub'>{sub}</p></div>"""


# ----------------------------------------------------------------------- #
@st.cache_data
def get_clean_data():
    return load_and_clean("LoanUncleanedDataset.csv")


@st.cache_data
def get_raw_data():
    return pd.read_csv("LoanUncleanedDataset.csv")


@st.cache_resource
def get_model():
    return joblib.load("model.pkl")


@st.cache_data
def get_metrics():
    with open("metrics.json") as f:
        return json.load(f)


@st.cache_data
def get_feature_importance():
    return pd.read_csv("feature_importance.csv")


df = get_clean_data()
raw_df = get_raw_data()
model = get_model()
metrics_json = get_metrics()
metrics = metrics_json["metrics"]
roc = metrics_json["roc"]
fi_df = get_feature_importance()

CHART_COLORS = {"Approved": POSITIVE, "Rejected": NEGATIVE}

# ----------------------------------------------------------------------- #
# Sidebar
# ----------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(
        "<div style='padding:8px 0 20px 0;'>"
        "<div style='font-size:20px;font-weight:800;color:white;'>🏦 FinVerse</div>"
        "<div style='font-size:12px;color:#AEB8D6;'>Loan Intelligence Platform</div></div>",
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigate",
        ["Overview", "Data Quality", "Portfolio Insights", "Loan Decision Tool", "Model Performance"],
        label_visibility="collapsed",
    )
    st.markdown("<hr style='border-color:#2A3B6B;'>", unsafe_allow_html=True)
    st.caption("Logistic Regression · scikit-learn Pipeline")
    st.caption("Internal decision-support tool. Not a final credit decision.")

# ----------------------------------------------------------------------- #
st.markdown(f"""
<div class='brand-bar'>
    <div>
        <h1>🏦 FinVerse — Loan Intelligence Platform</h1>
        <p>Data-driven loan approval decisioning &amp; portfolio analytics</p>
    </div>
    <div class='brand-badge'>MODEL v1.0 · LIVE</div>
</div>
""", unsafe_allow_html=True)

# ====================================================================== #
if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_card("Applications Analyzed", f"{len(df):,}", "post-cleaning dataset"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Model Accuracy", f"{metrics['accuracy']*100:.1f}%", "held-out test set"), unsafe_allow_html=True)
    c3.markdown(kpi_card("ROC-AUC Score", f"{metrics['roc_auc']:.3f}", "discrimination power"), unsafe_allow_html=True)
    c4.markdown(kpi_card("Historical Approval Rate", f"{metrics['approval_rate']*100:.1f}%", "of clean applications"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("<div class='section-title'>About this platform</div>", unsafe_allow_html=True)
        st.markdown("""
        FinVerse's Loan Intelligence Platform turns raw, unaudited loan
        applications into a governed decision-support workflow:

        - **Data Quality** — full audit trail of cleaning rules applied to raw applicant data
        - **Portfolio Insights** — interactive analytics across income, credit score, and region
        - **Loan Decision Tool** — real-time approval scoring for a new application
        - **Model Performance** — accuracy, confusion matrix, ROC curve, and feature drivers

        This tool is designed to *support* underwriting decisions, not replace human judgment.
        """)
    with right:
        st.markdown("<div class='section-title'>Portfolio Snapshot</div>", unsafe_allow_html=True)
        counts = df["Loan Status"].value_counts().rename({0: "Rejected", 1: "Approved"})
        fig = px.pie(values=counts.values, names=counts.index, hole=0.55,
                     color=counts.index, color_discrete_map=CHART_COLORS)
        fig.update_layout(showlegend=True, margin=dict(t=10, b=10, l=10, r=10), height=280)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "<div class='footer-note'>FinVerse Loan Intelligence Platform · "
        "For demonstration purposes only · Not a live credit decisioning system</div>",
        unsafe_allow_html=True,
    )

# ====================================================================== #
elif page == "Data Quality":
    st.markdown("<div class='section-title'>Data Quality &amp; Cleaning Audit</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='info-banner'>The raw application feed contained inconsistent labels, "
        "out-of-range values, and duplicate records. Every rule below was applied "
        "before the data was used for modeling.</div>",
        unsafe_allow_html=True,
    )

    steps = pd.DataFrame({
        "Field": ["Age", "Monthly Income", "Guarantor Income", "Loan Amount",
                  "Loan Duration", "CIBIL Score", "Employment Years", "Existing Loans",
                  "Loan Status", "Missing values", "Outliers", "Rural indicator"],
        "Rule Applied": [
            "Retain 18–80; non-numeric or out-of-range → removed",
            "Retain > 0; missing → removed",
            "Retain ≥ 0; missing → removed",
            "Retain > 0; missing → removed",
            "Retain > 0; missing → removed",
            "Retain 300–900; missing → removed",
            "Retain ≥ 0; missing → removed",
            "Retain ≥ 0; missing → removed",
            "Normalized YES/NO/approve/reject/one/zero/1/0 → binary outcome",
            "Median-imputed for any remaining gaps",
            "Removed via IQR method (1.5× interquartile range)",
            "Dropped — redundant once Semi-Urban / Urban are known",
        ],
    })
    st.dataframe(steps, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    c1.markdown(kpi_card("Raw Records", f"{raw_df.shape[0]:,}"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Clean Records", f"{df.shape[0]:,}"), unsafe_allow_html=True)
    c3.markdown(kpi_card("Records Removed", f"{raw_df.shape[0]-df.shape[0]:,}",
                          f"{(1 - df.shape[0]/raw_df.shape[0])*100:.1f}% of raw feed"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Raw feed (sample)**")
        st.dataframe(raw_df.head(8), use_container_width=True)
    with col2:
        st.markdown("**Cleaned dataset (sample)**")
        st.dataframe(df.head(8), use_container_width=True)

    st.download_button("Export cleaned dataset (CSV)", df.to_csv(index=False).encode("utf-8"),
                        "LoanCleanedDataset.csv", "text/csv")

# ====================================================================== #
elif page == "Portfolio Insights":
    st.markdown("<div class='section-title'>Portfolio Insights</div>", unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["Approval Trends", "Income & Credit Profile", "Correlation Analysis"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            counts = df["Loan Status"].value_counts().rename({0: "Rejected", 1: "Approved"})
            fig = px.pie(values=counts.values, names=counts.index, title="Loan Outcome Distribution",
                         color=counts.index, color_discrete_map=CHART_COLORS, hole=0.45)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.histogram(df, x="Age", color=df["Loan Status"].map({0: "Rejected", 1: "Approved"}),
                                nbins=30, barmode="overlay", opacity=0.75, title="Applicant Age by Outcome",
                                color_discrete_map=CHART_COLORS)
            fig.update_layout(legend_title_text="Outcome")
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.box(df, x=df["Loan Status"].map({0: "Rejected", 1: "Approved"}), y="CIBIL Score",
                         color=df["Loan Status"].map({0: "Rejected", 1: "Approved"}),
                         title="CIBIL Score by Outcome", color_discrete_map=CHART_COLORS)
            fig.update_layout(legend_title_text="Outcome", xaxis_title="Outcome")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            sample = df.sample(min(2000, len(df)), random_state=1)
            fig = px.scatter(sample, x="Monthly Income (Rupees)", y="Loan Amount (Rupees)",
                              color=sample["Loan Status"].map({0: "Rejected", 1: "Approved"}),
                              title="Requested Amount vs. Income", color_discrete_map=CHART_COLORS, opacity=0.6)
            fig.update_layout(legend_title_text="Outcome")
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        corr = df.corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", title="Feature Correlation Matrix")
        st.plotly_chart(fig, use_container_width=True)

# ====================================================================== #
elif page == "Loan Decision Tool":
    st.markdown("<div class='section-title'>Loan Decision Tool</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='info-banner'>Enter applicant details to generate a real-time, "
        "model-based approval recommendation.</div>",
        unsafe_allow_html=True,
    )

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Applicant Age", 18, 80, 35)
            monthly_income = st.number_input("Monthly Income (₹)", 1, 2_000_000, 60000, step=1000)
            guarantor_income = st.number_input("Guarantor Income (₹)", 0, 2_000_000, 0, step=1000)
        with c2:
            loan_amount = st.number_input("Requested Loan Amount (₹)", 1000, 10_000_000, 1_000_000, step=10000)
            loan_duration = st.selectbox("Loan Duration (months)", [12, 24, 36, 60, 84, 120, 180, 240, 360], index=4)
            cibil_score = st.slider("CIBIL Score", 300, 900, 700)
        with c3:
            employment_years = st.number_input("Employment Years", 0, 60, 5)
            existing_loans = st.number_input("Existing Loans", 0, 10, 0)
            region = st.selectbox("Applicant Region", ["Rural", "Semi-Urban", "Urban"])

        submitted = st.form_submit_button("Generate Decision", use_container_width=True)
    if submitted:
        row = {
            "Age": age,
            "Monthly Income (Rupees)": monthly_income,
            "Guarantor Income (Rupees)": guarantor_income,
            "Loan Amount (Rupees)": loan_amount,
            "Loan Duration (Month)": loan_duration,
            "CIBIL Score": cibil_score,
            "Employment Years": employment_years,
            "Existing Loans": existing_loans,
            "Semi-Urban": 1 if region == "Semi-Urban" else 0,
            "Urban": 1 if region == "Urban" else 0,
        }
        X_new = pd.DataFrame([row])[FEATURE_COLUMNS]
        proba = model.predict_proba(X_new)[0][1]
        pred = int(proba >= 0.5)

        st.markdown("<br>", unsafe_allow_html=True)
        r1, r2 = st.columns([1, 1])
        with r1:
            if pred == 1:
                st.markdown(f"<div class='result-card result-approve'><h2>✅ Recommended: Approve</h2>"
                             f"<p>Model confidence: {proba*100:.1f}%</p></div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='result-card result-reject'><h2>⛔ Recommended: Decline</h2>"
                             f"<p>Model confidence: {(1-proba)*100:.1f}%</p></div>", unsafe_allow_html=True)
        with r2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=proba * 100,
                title={"text": "Approval Probability (%)", "font": {"color": INK, "size": 15}},
                number={"font": {"color": INK, "size": 40}},
                gauge={"axis": {"range": [0, 100], "tickcolor": MUTED},
                       "bar": {"color": POSITIVE if pred == 1 else NEGATIVE},
                       "bgcolor": "white",
                       "bordercolor": CARD_BORDER,
                       "steps": [{"range": [0, 50], "color": "#FDEDEC"}, {"range": [50, 100], "color": "#E9F9EF"}]},
            ))
            fig.update_layout(
                height=240, margin=dict(l=20, r=20, t=40, b=10),
                paper_bgcolor="white", plot_bgcolor="white",
                font=dict(color=INK),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.caption("This recommendation is generated by a statistical model and should be reviewed "
                    "by a credit officer before any final decision.")

# ====================================================================== #
elif page == "Model Performance":
    st.markdown("<div class='section-title'>Model Performance</div>", unsafe_allow_html=True)
    st.caption("Logistic Regression · trained on an 80/20 split of the cleaned application data")

    cols = st.columns(5)
    labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    for col, label, key in zip(cols, labels, keys):
        val = f"{metrics[key]*100:.1f}%" if key != "roc_auc" else f"{metrics[key]:.3f}"
        col.markdown(kpi_card(label, val), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        cm = np.array(metrics["confusion_matrix"])
        fig = px.imshow(cm, text_auto=True, x=["Predicted Decline", "Predicted Approve"],
                         y=["Actual Decline", "Actual Approve"], color_continuous_scale="Blues",
                         title="Confusion Matrix")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name="Model",
                                  line=dict(color=PRIMARY, width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline",
                                  line=dict(dash="dash", color="gray")))
        fig.update_layout(title=f"ROC Curve (AUC = {metrics['roc_auc']:.3f})",
                           xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-title'>Feature Drivers (|coefficient|)</div>", unsafe_allow_html=True)
    fig = px.bar(fi_df, x="importance", y="feature", orientation="h", color="importance",
                 color_continuous_scale="Blues", title="")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "<div class='footer-note'>FinVerse Loan Intelligence Platform · "
        "Model trained for demonstration purposes on a synthetic dataset</div>",
        unsafe_allow_html=True,
    )
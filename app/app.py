"""
===========================================================
BANK CUSTOMER SUBSCRIPTION DECISION SUPPORT APPLICATION
===========================================================

Course      : CDS6314 – Data Mining
Project     : Customer Subscription Prediction using Data Mining Techniques
Application : Streamlit Web Application (Decision Support Tool)

Group       : Group P37

Tea1. Venggadanaathan A/L K.Salvam - 1231303562
2. Pavithira Saravanan - 1211110400
3. Tharraniah Tamilwanan - 1211111799
 applicable)

-----------------------------------------------------------
PROJECT DESCRIPTION
-----------------------------------------------------------
This Streamlit application predicts whether a bank customer
is likely to subscribe to a term deposit based on past
marketing campaign data.

The application is designed as a simple, user-friendly
decision support tool for non-technical users such as
bank marketing officers. Users only need to input a few
basic customer and call-related details, and the system
will recommend whether a follow-up call is worthwhile.

-----------------------------------------------------------
DATASET
-----------------------------------------------------------
- Dataset: Bank Marketing Dataset (bank-additional-full.csv)
- Source : UCI Machine Learning Repository
- Records: 41,188 instances
- Features: 20 customer, campaign, and economic attributes
- Data Type: Verified real-world data from Portuguese
             bank direct marketing campaigns

-----------------------------------------------------------
DATA MINING TASK
-----------------------------------------------------------
Task Type  : Binary Classification
Target    : Customer subscription to a term deposit (Yes / No)

The model predicts the probability that a customer will
subscribe based on:
- Customer profile
- Campaign interaction details
- Contact history

-----------------------------------------------------------
MODELING APPROACH
-----------------------------------------------------------
- Data preprocessing using:
  - Missing value handling
  - Categorical encoding (One-Hot Encoding)
  - Feature transformation pipelines
- Machine Learning Model:
  - Random Forest Classifier
- Evaluation metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-score

-----------------------------------------------------------
APPLICATION WORKFLOW
-----------------------------------------------------------
1. User enters a small set of customer and call details
2. The trained model estimates the probability of subscription
3. The system displays:
   - Probability of customer saying “Yes”
   - A simple risk level (Low / Medium / High)
   - A follow-up recommendation based on a fixed threshold

-----------------------------------------------------------
IMPORTANT NOTES
-----------------------------------------------------------
- This application focuses on clarity and usability rather
  than technical complexity.
- The model is trained at application startup using the
  provided dataset to ensure portability across systems.
- The interface is intentionally simplified so that users
  without data science background can understand the results.

-----------------------------------------------------------
HOW TO RUN
-----------------------------------------------------------
From the project root directory:

    streamlit run app.py

-----------------------------------------------------------
DISCLAIMER
-----------------------------------------------------------
This application is developed for academic purposes as part
of the CDS6314 Data Mining course and should not be used as
a real-world banking decision system without further
validation.

===========================================================
"""

import os
import joblib
import pandas as pd
import streamlit as st

# =========================
# Config
# =========================
BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "bank_rf_pipeline.pkl")

#(no decision modes)
THRESHOLD = 0.40  # >= 40% → Follow up

# =========================
# Load model
# =========================
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

st.set_page_config(page_title="WILL THE CUSTOMER SUBSCRIBE?", layout="wide")

# =========================
# Styling 
# =========================
st.markdown(
    """
    <style>
      .stApp {
        background:
          radial-gradient(circle at 15% 15%, rgba(59,130,246,0.12), transparent 25%),
          radial-gradient(circle at 90% 25%, rgba(34,197,94,0.10), transparent 25%),
          linear-gradient(180deg, #ffffff 0%, #f7f7fb 100%);
      }

      .topbar {
        border: 1px solid rgba(0,0,0,0.08);
        background: rgba(255,255,255,0.92);
        border-radius: 22px;
        padding: 16px 18px;
        box-shadow: 0 12px 28px rgba(0,0,0,0.07);
        margin-bottom: 14px;
      }
      .top-title {
        font-size: 2.15rem;
        font-weight: 950;
        margin: 0;
        line-height: 1.05;
      }
      .top-sub {
        margin-top: 6px;
        color: #6b7280;
        font-size: 1.02rem;
        font-weight: 650;
      }

      .card {
        border: 1px solid rgba(0,0,0,0.08);
        background: rgba(255,255,255,0.95);
        border-radius: 18px;
        padding: 14px;
        box-shadow: 0 10px 24px rgba(0,0,0,0.06);
      }

      .tip {
        border-left: 6px solid rgba(59,130,246,0.9);
        background: rgba(59,130,246,0.08);
        padding: 10px 12px;
        border-radius: 14px;
        font-weight: 800;
      }

      .small {
        font-size: 0.92rem;
        color: #6b7280;
        font-weight: 650;
      }

      .chip {
        display:inline-block;
        padding: 7px 12px;
        border-radius: 999px;
        font-weight: 900;
        font-size: 0.95rem;
        border: 1px solid rgba(0,0,0,0.08);
      }
      .chip-green { background: rgba(34,197,94,0.14); color: #15803d; }
      .chip-amber { background: rgba(245,158,11,0.14); color: #92400e; }
      .chip-red   { background: rgba(239,68,68,0.14); color: #991b1b; }

      .kpi {
        font-size: 2.55rem;
        font-weight: 950;
        margin: 0;
      }
      .muted {
        color: rgba(0,0,0,0.60);
        font-weight: 700;
      }

      .result-card {
        border-radius: 18px;
        padding: 14px 16px;
        box-shadow: 0 10px 24px rgba(0,0,0,0.06);
        border: 1.5px solid rgba(0,0,0,0.08);
      }

      .btn-note {
        margin-top: 6px;
        font-size: 0.92rem;
        color: rgba(0,0,0,0.55);
        font-weight: 650;
      }
    </style>
    """,
    unsafe_allow_html=True
)

if model is None:
    st.error("Model file is missing. Please ensure models/bank_rf_pipeline.pkl exists.")
    st.stop()

# =========================
# Label mappings 
# =========================
JOB_OPTIONS = {
    "Admin / Office": "admin.",
    "Blue-collar": "blue-collar",
    "Entrepreneur": "entrepreneur",
    "Housemaid": "housemaid",
    "Management": "management",
    "Retired": "retired",
    "Self-employed": "self-employed",
    "Services": "services",
    "Student": "student",
    "Technician": "technician",
    "Unemployed": "unemployed",
    "Unknown": "unknown",
}

EDU_OPTIONS = {
    "Basic Education (4 years)": "basic.4y",
    "Basic Education (6 years)": "basic.6y",
    "Basic Education (9 years)": "basic.9y",
    "High School": "high.school",
    "Illiterate": "illiterate",
    "Professional Course": "professional.course",
    "University Degree": "university.degree",
    "Unknown": "unknown",
}

MONTH_OPTIONS = {
    "March": "mar",
    "April": "apr",
    "May": "may",
    "June": "jun",
    "July": "jul",
    "August": "aug",
    "September": "sep",
    "October": "oct",
    "November": "nov",
    "December": "dec",
}

CONTACT_OPTIONS = {
    "Mobile (cellular)": "cellular",
    "Telephone (landline)": "telephone",
}

POUTCOME_OPTIONS = {
    "No previous campaign": "nonexistent",
    "Previous success": "success",
    "Previous failure": "failure",
}

# =========================
# Helpers
# =========================
def risk_band(p: float) -> str:
    if p >= 0.55:
        return "green"
    if p >= 0.40:
        return "amber"
    return "red"

def chip_html(band: str) -> str:
    if band == "green":
        return "<span class='chip chip-green'>High chance</span>"
    if band == "amber":
        return "<span class='chip chip-amber'>Medium chance</span>"
    return "<span class='chip chip-red'>Low chance</span>"

def next_steps(band: str):
    if band == "green":
        return [
            "Follow up is recommended.",
            "Keep it short and highlight 1–2 key benefits."
        ]
    if band == "amber":
        return [
            "This is a maybe. Follow up if you have time.",
            "Explain clearly and answer questions to the customers."
        ]
    return [
        "Not recommended to spend more calls now.",
        "Focus on other customers first."
    ]

# =========================
# Header 
# =========================
st.markdown(
    """
    <div class="topbar">
      <p class="top-title">WILL THE CUSTOMER SUBSCRIBE??</p>
      <div class="top-sub">
        Enter a few details → Press <b>Check</b> → the app tells you if you should follow up.
      </div>
    </div>
    """,
    unsafe_allow_html=True
)

# =========================
# Layout
# =========================
left, right = st.columns([1.15, 0.85], gap="large")

# =========================
# Left: Inputs 
# =========================
with left:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<div class='tip'>Just enter what you know. Keep defaults if unsure.</div>", unsafe_allow_html=True)
    st.write("")

    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", 18, 100, 35)
    with c2:
        job_label = st.selectbox("Job", list(JOB_OPTIONS.keys()), index=0)
    with c3:
        edu_label = st.selectbox("Education", list(EDU_OPTIONS.keys()), index=0)

    c4, c5, c6 = st.columns(3)
    with c4:
        contact_label = st.selectbox("Contact method", list(CONTACT_OPTIONS.keys()), index=0)
    with c5:
        month_label = st.selectbox("Month", list(MONTH_OPTIONS.keys()), index=0)
    with c6:
        poutcome_label = st.selectbox("Previous outcome", list(POUTCOME_OPTIONS.keys()), index=0)

    st.write("")
    st.subheader("Call details")

    # Call duration 
    duration = st.slider("Call length (seconds)", 0, 1000, 200, step=100)
    st.caption("If you have not called yet, set this to 0.")

    c7, c8 = st.columns(2)
    with c7:
        campaign = st.number_input("Calls made in this campaign", 1, 50, 2)
    with c8:
        contacted_before = st.radio("Contacted before?", ["No", "Yes"], horizontal=True)

    # messy pdays
    if contacted_before == "Yes":
        pdays = int(st.slider("Days since last contact", 1, 365, 30, step=1))
    else:
        pdays = 999
        st.caption("No previous contact selected → handled automatically.")

    st.markdown("</div>", unsafe_allow_html=True)

# =========================
# Right: Result 
# =========================
with right:
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.markdown(
        "<div class='small'><b>Simple rule:</b> If chance is <b>40% or more</b>, recommend follow up.</div>",
        unsafe_allow_html=True
    )
    st.write("")

    if st.button("CHECK", use_container_width=True):
        # Convert labels to dataset codes
        job = JOB_OPTIONS[job_label]
        education = EDU_OPTIONS[edu_label]
        contact = CONTACT_OPTIONS[contact_label]
        month = MONTH_OPTIONS[month_label]
        poutcome = POUTCOME_OPTIONS[poutcome_label]
        # These extra fields are required by the model pipeline.
        # We keep them as safe defaults so the app stays simple (no extra inputs).
        input_df = pd.DataFrame([{
            "age": age,
            "job": job,
            "marital": "unknown",
            "education": education,
            "default": "unknown",
            "housing": "unknown",
            "loan": "unknown",
            "contact": contact,
            "month": month,
            "day_of_week": "mon",
            "duration": duration,
            "campaign": campaign,
            "pdays": pdays,
            "previous": 0,
            "poutcome": poutcome,
            "emp.var.rate": 1.1,
            "cons.price.idx": 93.99,
            "cons.conf.idx": -36.4,
            "euribor3m": 4.85,
            "nr.employed": 5191.0
        }])

        p = float(model.predict_proba(input_df)[:, 1][0])
        band = risk_band(p)
        
        if band == "green":
            bg = "rgba(34,197,94,0.14)"
            border = "rgba(34,197,94,0.55)"
            title = "HIGH CHANCE"
            short = "This person looks likely to say YES."
        elif band == "amber":
            bg = "rgba(245,158,11,0.14)"
            border = "rgba(245,158,11,0.55)"
            title = "MAYBE"
            short = "This person might say YES."
        else:
            bg = "rgba(239,68,68,0.14)"
            border = "rgba(239,68,68,0.55)"
            title = "UNLIKELY"
            short = "This person is not likely to say YES."

        decision_bool = (p >= THRESHOLD)
        decision_text = "Follow up" if decision_bool else "Do not follow up (for now)"

        st.markdown(
            f"""
            <div class="result-card" style="background:{bg}; border-color:{border};">
              <div style="font-weight:950; font-size:1.25rem; margin-bottom:6px;">{title}</div>
              <div class="kpi">{p*100:.1f}%</div>
              <div class="muted" style="margin-top:6px;">Chance the customer says “Yes”</div>
              <div style="margin-top:10px;">{chip_html(band)}</div>
              <div style="margin-top:14px; font-weight:950; font-size:1.08rem;">
                Decision: {decision_text}
              </div>
              <div style="margin-top:6px; font-weight:750; color:rgba(0,0,0,0.62);">
                {short}
              </div>
              <div class="btn-note">Rule used: threshold = {THRESHOLD:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")
        st.write("**What to do next:**")
        for s in next_steps(band):
            st.write("• " + s)

        st.divider()

    st.markdown("</div>", unsafe_allow_html=True)

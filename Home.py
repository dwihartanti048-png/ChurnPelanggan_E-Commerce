
import streamlit as st

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="👥",
    layout="wide"
)

# ==========================================================
# CSS STYLING
# ==========================================================

st.markdown("""
<style>

/* BACKGROUND */

.stApp {
    background-color: #F5F7FA;
}

/* PAGE SPACING */

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* HERO SECTION */

.hero {
    width: 100%;
    background: linear-gradient(120deg, #103B65, #1976C9);
    padding: 40px 42px;
    border-radius: 18px;
    color: white;
    box-shadow: 0 6px 18px rgba(0,0,0,0.12);
    box-sizing: border-box;
}

.hero h1 {
    color: white !important;
    font-size: 34px;
    font-weight: 700;
    margin-top: 0;
    margin-bottom: 14px;
}

.hero p {
    color: #EAF3FC !important;
    font-size: 16px;
    line-height: 1.8;
    margin-bottom: 0;
}

/* ABOUT SECTION */

.about {
    width: 100%;
    background: white;
    padding: 27px 30px;
    border-radius: 16px;
    border: 1px solid #E5E7EB;
    box-shadow: 0 4px 14px rgba(0,0,0,0.05);
    margin-top: 24px;
    box-sizing: border-box;
}

.about h3 {
    color: #173F65 !important;
    font-size: 22px;
    margin-top: 0;
    margin-bottom: 15px;
}

.about p {
    color: #4B5563 !important;
    font-size: 15px;
    line-height: 1.8;
}

/* FEATURE TITLE */

.section-title {
    color: #173F65;
    font-size: 23px;
    font-weight: 700;
    margin-top: 32px;
    margin-bottom: 18px;
}

/* FEATURE CARDS */

.feature {
    background: white;
    padding: 24px;
    border-radius: 15px;
    border: 1px solid #E5E7EB;
    box-shadow: 0 4px 14px rgba(0,0,0,0.05);
    min-height: 150px;
    box-sizing: border-box;
}

.feature h4 {
    color: #174A78 !important;
    font-size: 17px;
    font-weight: 700;
    margin-top: 0;
    margin-bottom: 12px;
}

.feature p {
    color: #6B7280 !important;
    font-size: 14px;
    line-height: 1.7;
    margin-bottom: 0;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #6B7280;
    font-size: 13px;
    margin-top: 45px;
    padding: 20px 10px;
}

.footer hr {
    border: none;
    border-top: 1px solid #E5E7EB;
    margin-bottom: 20px;
}

.copyright {
    color: #9CA3AF;
    font-size: 12px;
    line-height: 1.8;
    margin-top: 15px;
}

/* RESPONSIVE */

@media (max-width: 768px) {

    .hero {
        padding: 28px 22px;
    }

    .hero h1 {
        font-size: 26px;
    }

    .about {
        padding: 22px;
    }

    .feature {
        margin-bottom: 12px;
    }

}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# HERO SECTION
# ==========================================================

st.markdown("""
<div class="hero">

<h1>👥🛒 Customer Churn Prediction System 👥🛒</h1>

<p>
Sistem prediksi Customer Churn berbasis
<b>Explainable Artificial Intelligence</b>
menggunakan algoritma <b>XGBoost</b> dan
<b>SHAP</b> untuk mengidentifikasi pelanggan
berisiko churn serta mendukung strategi retensi pelanggan.
</p>

</div>
""", unsafe_allow_html=True)


# ==========================================================
# ABOUT SYSTEM
# ==========================================================

st.markdown("""
<div class="about">

<h3>ℹ️ Tentang Sistem</h3>

<p>
Aplikasi ini mengimplementasikan Machine Learning
menggunakan <b>Extreme Gradient Boosting (XGBoost)</b>
yang dikombinasikan dengan
<b>SHAP (SHapley Additive exPlanations)</b>.
</p>

<p>
Sistem digunakan untuk memprediksi kemungkinan pelanggan
melakukan churn, menjelaskan faktor yang memengaruhi hasil
prediksi, serta mendukung pengambilan keputusan dalam
strategi retensi pelanggan.
</p>

</div>
""", unsafe_allow_html=True)


# ==========================================================
# MAIN FEATURES
# ==========================================================

st.markdown("""
<div class="section-title">
Fitur Utama
</div>
""", unsafe_allow_html=True)


col1, col2, col3 = st.columns(3, gap="medium")


# ==========================================================
# FEATURE 1 - PREDICTION
# ==========================================================

with col1:

    st.markdown("""
    <div class="feature">

    <h4>🎯 Prediksi Churn</h4>

    <p>
    Mengidentifikasi pelanggan berdasarkan
    probabilitas risiko churn menggunakan
    algoritma XGBoost.
    </p>

    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# FEATURE 2 - SHAP
# ==========================================================

with col2:

    st.markdown("""
    <div class="feature">

    <h4>📊 SHAP Explainability</h4>

    <p>
    Menjelaskan faktor-faktor yang memengaruhi
    prediksi churn secara global maupun
    individual.
    </p>

    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# FEATURE 3 - RETENTION
# ==========================================================

with col3:

    st.markdown("""
    <div class="feature">

    <h4>💡 Strategi Retensi</h4>

    <p>
    Mendukung identifikasi pelanggan berisiko
    dan penyusunan rekomendasi tindakan
    retensi pelanggan.
    </p>

    </div>
    """, unsafe_allow_html=True)


# ==========================================================
# FOOTER / COPYRIGHT
# ==========================================================

st.markdown("""
<div class="footer">

<hr>

<br>


<div class="copyright">

© 2026 Customer Churn Prediction System

<br>


</div>

</div>
""", unsafe_allow_html=True)

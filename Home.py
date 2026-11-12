import streamlit as st

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="🎯",
    layout="wide"
)

# ==========================================================
# CSS
# ==========================================================

st.markdown("""
<style>

.main{
    background:#F5F7FA;
}

/* ================= HERO ================= */

.hero{

    width:100%;

    background:linear-gradient(90deg,#0F4C81,#1565C0);

    padding:45px;

    border-radius:20px;

    color:white;

    box-shadow:0px 8px 20px rgba(0,0,0,.15);

}

.hero h1{

    color:white;

    font-size:42px;

    margin-bottom:10px;

}

.hero p{

    color:white;

    font-size:18px;

}

/* ================= BOX ================= */

.box{

    width:100%;

    min-height:320px;

    background:white;

    padding:30px;

    border-radius:18px;

    border:1px solid #E5E7EB;

    box-shadow:0px 6px 18px rgba(0,0,0,.08);

    box-sizing:border-box;

}

/* ================= FOOTER ================= */

.footer{

    text-align:center;

    color:#6B7280;

    margin-top:40px;

    padding:20px;

}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# HERO
# ==========================================================

st.markdown("""

<div class="hero">

<h1>🎯 Customer Churn Prediction System</h1>

<p>

Explainable Artificial Intelligence menggunakan
<b>XGBoost + SHAP</b> untuk membantu perusahaan
memprediksi pelanggan yang berpotensi melakukan
<b>Customer Churn</b> serta memberikan rekomendasi
strategi retensi pelanggan.

</p>

</div>

""", unsafe_allow_html=True)

st.write("")

# ==========================================================
# TENTANG SISTEM
# ==========================================================

st.info("""

### ℹ️ Tentang Sistem

Sistem ini merupakan implementasi **Machine Learning**
menggunakan algoritma **Extreme Gradient Boosting (XGBoost)**
yang dipadukan dengan **Explainable Artificial Intelligence (SHAP)**.

Aplikasi ini membantu perusahaan dalam:

- Melakukan prediksi Customer Churn
- Menjelaskan hasil prediksi model
- Mengidentifikasi faktor penyebab churn
- Memberikan rekomendasi strategi retensi pelanggan

""")

st.write("")

# ==========================================================
# TUJUAN SISTEM
# ==========================================================

st.markdown("""

<div class="box">
<h2>🎯 Tujuan Sistem</h2>
<hr>
<ul style="font-size:17px; line-height:2;">

<li>Memprediksi pelanggan yang berpotensi melakukan <b>Customer Churn</b>.</li>

<li>Mengevaluasi performa model menggunakan algoritma <b>XGBoost</b>.</li>

<li>Menjelaskan hasil prediksi menggunakan <b>SHAP Explainability</b>.</li>

<li>Mengidentifikasi faktor-faktor yang paling berpengaruh terhadap churn.</li>

<li>Membantu perusahaan dalam menyusun strategi retensi pelanggan.</li>

</ul>

</div>

""", unsafe_allow_html=True)

st.write("")

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("""

<div class="footer">

<hr>

<b>Customer Churn Prediction System</b><br>

Explainable Artificial Intelligence using <b>XGBoost</b> + <b>SHAP</b>

</div>

""", unsafe_allow_html=True)
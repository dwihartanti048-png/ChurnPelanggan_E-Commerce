
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from xgboost import XGBClassifier
from scipy import sparse

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="SHAP Local",
    page_icon="👤",
    layout="wide"
)

# =========================================================
# HEADER
# =========================================================

st.markdown("""
    <div style="
        background: linear-gradient(90deg, #123B68, #2874A6);
        padding: 22px;
        border-radius: 12px;
        margin-bottom: 20px;
    ">
        <h1 style="color:white; margin:0;">
            👤 SHAP Local Explanation
        </h1>
        <p style="color:#EAF2F8; margin:5px 0 0 0;">
            Interpretasi prediksi churn pelanggan secara individual
            menggunakan SHAP.
        </p>
    </div>
""", unsafe_allow_html=True)

st.write("""
Halaman SHAP Local digunakan untuk menjelaskan alasan model
XGBoost memprediksi seorang pelanggan sebagai Churn atau
Not Churn. Analisis dilakukan dengan melihat kontribusi
setiap fitur terhadap hasil prediksi pelanggan tersebut.
""")

# =========================================================
# CEK STATUS MODEL
# =========================================================

if not st.session_state.get("training_done", False):
    st.warning(
        "Model belum dilatih. Silakan lakukan proses Training terlebih dahulu."
    )
    st.stop()

if not st.session_state.get("split_done", False):
    st.warning(
        "Data Train-Test Split belum tersedia."
    )
    st.stop()

final_model = st.session_state.get("final_model")
X_test = st.session_state.get("X_test")
y_test = st.session_state.get("y_test")

if final_model is None:
    st.error("Final model tidak ditemukan.")
    st.stop()

if X_test is None or len(X_test) == 0:
    st.error("Data testing tidak tersedia atau kosong.")
    st.stop()

# =========================================================
# MENGAMBIL MODEL DAN PREPROCESSOR
# =========================================================

try:

    if not hasattr(final_model, "named_steps"):
        st.error(
            "Model bukan pipeline yang dikenali. "
            "Pastikan model berasal dari proses Training."
        )
        st.stop()

    pipeline_steps = final_model.named_steps

    # Mencari model XGBoost
    xgb_model = None

    for step_name, step_model in pipeline_steps.items():

        if isinstance(step_model, XGBClassifier):
            xgb_model = step_model
            break

    if xgb_model is None:
        st.error(
            "XGBClassifier tidak ditemukan dalam pipeline."
        )
        st.stop()

    # Mencari preprocessor
    preprocessor = None

    for step_name, step_model in pipeline_steps.items():

        if step_model is xgb_model:
            break

        if hasattr(step_model, "transform"):
            preprocessor = step_model

    if preprocessor is None:
        st.error(
            "Preprocessor tidak ditemukan dalam pipeline."
        )
        st.stop()

except Exception as e:

    st.error(f"Terjadi kesalahan membaca model: {e}")
    st.stop()

# =========================================================
# INFORMASI DATA
# =========================================================

st.subheader("1. Informasi Data Pelanggan")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Jumlah Data Testing",
        f"{len(X_test):,}"
    )

with col2:
    st.metric(
        "Jumlah Fitur",
        X_test.shape[1]
    )

with col3:
    st.metric(
        "Model",
        "XGBoost"
    )

st.divider()

# =========================================================
# MEMILIH DATA PELANGGAN
# =========================================================

st.subheader("2. Pilih Pelanggan yang Akan Dianalisis")

st.write("""
Pilih salah satu baris data testing untuk melihat penjelasan
prediksi churn secara individual.
""")

selected_position = st.selectbox(
    "Pilih Nomor Data Pelanggan",
    options=list(range(len(X_test))),
    format_func=lambda x: f"Pelanggan ke-{x + 1}",
    index=0
)

# Mengambil satu baris berdasarkan posisi
selected_customer = X_test.iloc[[selected_position]]

# Mengambil label aktual jika tersedia
actual_label = None

if y_test is not None:

    actual_label = np.asarray(y_test)[selected_position]

# =========================================================
# MENAMPILKAN DATA PELANGGAN
# =========================================================

st.subheader("3. Informasi Fitur Pelanggan")

customer_display = selected_customer.T.reset_index()

customer_display.columns = [
    "Fitur",
    "Nilai"
]

st.dataframe(
    customer_display,
    use_container_width=True,
    hide_index=True
)

st.divider()

# =========================================================
# PREDIKSI MODEL
# =========================================================

st.subheader("4. Hasil Prediksi Pelanggan")

try:

    predicted_class = int(
        final_model.predict(selected_customer)[0]
    )

    predicted_probability = float(
        final_model.predict_proba(selected_customer)[0, 1]
    )

    predicted_label = (
        "Churn" if predicted_class == 1 else "Not Churn"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Prediksi Pelanggan",
            predicted_label
        )

    with col2:
        st.metric(
            "Probabilitas Churn",
            f"{predicted_probability * 100:.2f}%"
        )

    with col3:

        if actual_label is not None:

            actual_text = (
                "Churn" if int(actual_label) == 1
                else "Not Churn"
            )

            st.metric(
                "Kelas Aktual",
                actual_text
            )

        else:
            st.metric(
                "Kelas Aktual",
                "Tidak tersedia"
            )

    if predicted_class == 1:

        st.warning(
            "Model mengidentifikasi pelanggan ini sebagai "
            "pelanggan yang berpotensi melakukan churn."
        )

    else:

        st.success(
            "Model mengidentifikasi pelanggan ini sebagai "
            "pelanggan yang tidak berpotensi melakukan churn."
        )

except Exception as e:

    st.error(f"Gagal melakukan prediksi: {e}")
    st.stop()

st.divider()

# =========================================================
# TRANSFORMASI DATA
# =========================================================

st.subheader("5. Proses Perhitungan SHAP Local")

try:

    X_transformed = preprocessor.transform(
        selected_customer
    )

    if sparse.issparse(X_transformed):
        X_transformed = X_transformed.toarray()

    X_transformed = np.asarray(X_transformed)

    # Mengambil nama fitur hasil preprocessing
    try:

        feature_names = preprocessor.get_feature_names_out()

        feature_names = [
            str(name).split("__", 1)[-1]
            for name in feature_names
        ]

    except Exception:

        feature_names = [
            f"Feature_{i+1}"
            for i in range(X_transformed.shape[1])
        ]

    if len(feature_names) != X_transformed.shape[1]:

        feature_names = [
            f"Feature_{i+1}"
            for i in range(X_transformed.shape[1])
        ]

    X_local = pd.DataFrame(
        X_transformed,
        columns=feature_names
    )

    # =====================================================
    # SHAP TREE EXPLAINER
    # =====================================================

    explainer = shap.TreeExplainer(xgb_model)

    shap_values = explainer.shap_values(
        X_local
    )

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap_values = np.asarray(shap_values)

    # Menangani beberapa format output SHAP
    if shap_values.ndim == 3:

        if shap_values.shape[-1] == 2:
            shap_values = shap_values[:, :, 1]

        elif shap_values.shape[1] == 2:
            shap_values = shap_values[:, 1, :]

        else:
            raise ValueError(
                "Format nilai SHAP tidak dikenali."
            )

    if shap_values.shape != X_local.shape:

        raise ValueError(
            f"Dimensi SHAP {shap_values.shape} "
            f"tidak sesuai dengan data {X_local.shape}."
        )

    local_shap_values = shap_values[0]

    # Mengambil base value
    base_value = np.asarray(
        explainer.expected_value
    )

    if base_value.ndim == 0:

        base_value = float(base_value)

    elif base_value.size == 1:

        base_value = float(base_value.reshape(-1)[0])

    elif base_value.size == 2:

        base_value = float(base_value.reshape(-1)[1])

    else:

        raise ValueError(
            "Format expected_value tidak dikenali."
        )

    # =====================================================
    # MEMBUAT SHAP EXPLANATION
    # =====================================================

    explanation = shap.Explanation(
        values=local_shap_values,
        base_values=base_value,
        data=X_local.iloc[0].values,
        feature_names=feature_names
    )

    st.success(
        "Perhitungan SHAP Local berhasil dilakukan."
    )

except Exception as e:

    st.error(
        f"Terjadi kesalahan saat menghitung SHAP Local: {e}"
    )

    st.stop()

# =========================================================
# 6. SHAP WATERFALL PLOT
# =========================================================

st.divider()

st.subheader("6. SHAP Waterfall Plot")

st.write("""
Waterfall Plot menunjukkan bagaimana kontribusi setiap fitur
mengubah nilai dasar model (base value) hingga menghasilkan
output prediksi untuk pelanggan yang dipilih.

Nilai SHAP positif mendorong output model ke arah Churn,
sedangkan nilai SHAP negatif mendorong output menjauhi Churn.
""")

fig = plt.figure(figsize=(11, 7))

shap.plots.waterfall(
    explanation,
    max_display=15,
    show=False
)

plt.title(
    "SHAP Local - Waterfall Plot",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()

st.pyplot(fig, clear_figure=True)
plt.close("all")

# =========================================================
# 7. SHAP FORCE PLOT
# =========================================================

st.divider()

st.subheader("7. SHAP Force Plot")

st.write("""
Force Plot memperlihatkan kontribusi fitur yang mendorong
prediksi ke arah Churn dan fitur yang mendorong prediksi
menjauhi Churn.
""")

fig = plt.figure(figsize=(14, 3))

shap.force_plot(
    base_value,
    local_shap_values,
    X_local.iloc[0],
    matplotlib=True,
    show=False
)

plt.tight_layout()

st.pyplot(fig, clear_figure=True)
plt.close("all")

# =========================================================
# 8. TABEL KONTRIBUSI FITUR
# =========================================================

st.divider()

st.subheader("8. Tabel Kontribusi Fitur")

contribution_df = pd.DataFrame({
    "Feature": feature_names,
    "Feature Value": X_local.iloc[0].values,
    "SHAP Value": local_shap_values
})

contribution_df["Direction"] = np.where(
    contribution_df["SHAP Value"] > 0,
    "Mendorong Churn",
    np.where(
        contribution_df["SHAP Value"] < 0,
        "Menjauhi Churn",
        "Tidak Berpengaruh"
    )
)

contribution_df["Absolute SHAP"] = np.abs(
    contribution_df["SHAP Value"]
)

contribution_df = contribution_df.sort_values(
    by="Absolute SHAP",
    ascending=False
).reset_index(drop=True)

st.dataframe(
    contribution_df.style.format({
        "SHAP Value": "{:.6f}",
        "Absolute SHAP": "{:.6f}"
    }),
    use_container_width=True
)

# =========================================================
# 9. FITUR YANG PALING BERPENGARUH
# =========================================================

st.divider()

st.subheader("9. Faktor yang Paling Memengaruhi Prediksi")

top_features = contribution_df.head(5)

for _, row in top_features.iterrows():

    if row["SHAP Value"] > 0:

        st.markdown(
            f"- **{row['Feature']}**: "
            f"mendorong prediksi ke arah Churn "
            f"(SHAP = {row['SHAP Value']:.6f})."
        )

    elif row["SHAP Value"] < 0:

        st.markdown(
            f"- **{row['Feature']}**: "
            f"mendorong prediksi menjauhi Churn "
            f"(SHAP = {row['SHAP Value']:.6f})."
        )

    else:

        st.markdown(
            f"- **{row['Feature']}**: "
            f"tidak memberikan kontribusi pada output model "
            f"(SHAP = 0)."
        )

# =========================================================
# 10. DOWNLOAD HASIL SHAP LOCAL
# =========================================================

st.divider()

st.subheader("10. Download Hasil Analisis")

csv = contribution_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download Hasil SHAP Local",
    data=csv,
    file_name=f"shap_local_pelanggan_{selected_position + 1}.csv",
    mime="text/csv",
    use_container_width=True
)

# =========================================================
# 11. KESIMPULAN
# =========================================================

st.divider()

st.subheader("11. Ringkasan Interpretasi")

st.markdown(f"""
Berdasarkan hasil analisis SHAP Local, model XGBoost
memprediksi pelanggan yang dipilih sebagai **{predicted_label}**
dengan probabilitas churn sebesar
**{predicted_probability * 100:.2f}%**.

Interpretasi SHAP menunjukkan kontribusi masing-masing fitur
terhadap output model untuk pelanggan tersebut.

Informasi ini dapat digunakan untuk memahami alasan di balik
prediksi model dan menjadi salah satu pertimbangan dalam
menentukan pendekatan retensi pelanggan.
""")

st.caption("""
Catatan metodologi:
Nilai SHAP pada halaman ini menjelaskan kontribusi fitur
terhadap raw output (margin) model XGBoost untuk kelas positif.
Nilai tersebut bukan probabilitas secara langsung.
""")

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
    <div style="text-align:center; color:gray; padding:10px;">
        Customer Churn Prediction using XGBoost and SHAP
        <br>
        © 2026
    </div>
""", unsafe_allow_html=True)

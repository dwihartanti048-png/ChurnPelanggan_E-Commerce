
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
    page_title="SHAP Global",
    page_icon="🌍",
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
            🌍 SHAP Global Explanation
        </h1>
        <p style="color:#EAF2F8; margin:5px 0 0 0;">
            Analisis faktor-faktor yang memengaruhi prediksi
            churn pelanggan menggunakan SHAP.
        </p>
    </div>
""", unsafe_allow_html=True)

st.write("""
Halaman SHAP Global digunakan untuk mengetahui tingkat
kepentingan setiap fitur dalam memengaruhi hasil prediksi
model XGBoost secara keseluruhan.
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

if final_model is None:
    st.error("Final model tidak ditemukan.")
    st.stop()

if X_test is None or len(X_test) == 0:
    st.error("Data testing tidak tersedia atau kosong.")
    st.stop()

# =========================================================
# INFORMASI DATA
# =========================================================

st.subheader("1. Informasi Analisis")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Jumlah Data Testing", f"{len(X_test):,}")

with col2:
    st.metric("Jumlah Fitur Awal", X_test.shape[1])

with col3:
    st.metric("Model", "XGBoost")

st.divider()

# =========================================================
# MENGAMBIL PREPROCESSOR DAN XGBOOST DARI PIPELINE
# =========================================================

try:

    # Mengambil pipeline dari final_model
    if not hasattr(final_model, "named_steps"):
        st.error(
            "Model bukan pipeline yang dikenali. "
            "Pastikan final_model berasal dari proses Training."
        )
        st.stop()

    pipeline_steps = final_model.named_steps

    # Mencari XGBoost classifier
    xgb_model = None

    for step_name, step_model in pipeline_steps.items():
        if isinstance(step_model, XGBClassifier):
            xgb_model = step_model
            break

    if xgb_model is None:
        st.error(
            "XGBClassifier tidak ditemukan dalam pipeline model."
        )
        st.stop()

    # Mengambil preprocessing pipeline
    preprocessor = None

    for step_name, step_model in pipeline_steps.items():

        if step_model is xgb_model:
            break

        if hasattr(step_model, "transform"):
            preprocessor = step_model

    if preprocessor is None:
        st.error(
            "Preprocessor tidak ditemukan dalam pipeline model."
        )
        st.stop()

    # =====================================================
    # TRANSFORMASI DATA TESTING
    # =====================================================

    X_transformed = preprocessor.transform(X_test)

    # Mengubah sparse matrix menjadi dense matrix
    if sparse.issparse(X_transformed):
        X_transformed = X_transformed.toarray()

    X_transformed = np.asarray(X_transformed)

    # =====================================================
    # NAMA FITUR SETELAH PREPROCESSING
    # =====================================================

    try:
        feature_names = preprocessor.get_feature_names_out()

        # Membersihkan nama fitur dari nama transformer
        feature_names = [
            str(name).split("__", 1)[-1]
            for name in feature_names
        ]

    except Exception:
        feature_names = [
            f"Feature_{i+1}"
            for i in range(X_transformed.shape[1])
        ]

    # Memastikan jumlah nama fitur sesuai
    if len(feature_names) != X_transformed.shape[1]:
        feature_names = [
            f"Feature_{i+1}"
            for i in range(X_transformed.shape[1])
        ]

    # Membuat DataFrame hasil preprocessing
    X_shap = pd.DataFrame(
        X_transformed,
        columns=feature_names
    )

    # =====================================================
    # BATAS DATA UNTUK ANALISIS SHAP
    # =====================================================

    # Maksimal 1000 data testing untuk menjaga waktu komputasi
    max_samples = min(1000, len(X_shap))

    if len(X_shap) > max_samples:

        rng = np.random.default_rng(42)

        selected_indices = rng.choice(
            len(X_shap),
            size=max_samples,
            replace=False
        )

        X_shap = X_shap.iloc[
            np.sort(selected_indices)
        ].reset_index(drop=True)

    # =====================================================
    # MENJALANKAN SHAP TREE EXPLAINER
    # =====================================================

    st.subheader("2. Proses Perhitungan SHAP")

    st.write(
        "SHAP TreeExplainer digunakan untuk menghitung kontribusi "
        "setiap fitur terhadap output prediksi model XGBoost."
    )

    if st.button(
        "🔍 Jalankan Analisis SHAP Global",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Sedang menghitung nilai SHAP..."):

            explainer = shap.TreeExplainer(xgb_model)

            shap_values = explainer.shap_values(
                X_shap
            )

            # Menangani format SHAP untuk klasifikasi biner
            if isinstance(shap_values, list):
                shap_values = shap_values[1]

            shap_values = np.asarray(shap_values)

            # Beberapa versi SHAP mengembalikan
            # dimensi (jumlah data, fitur, kelas)
            if shap_values.ndim == 3:

                if shap_values.shape[-1] == 2:
                    shap_values = shap_values[:, :, 1]

                elif shap_values.shape[1] == 2:
                    shap_values = shap_values[:, 1, :]

                else:
                    raise ValueError(
                        "Format nilai SHAP tidak dikenali."
                    )

            if shap_values.shape != X_shap.shape:
                raise ValueError(
                    "Dimensi SHAP tidak sesuai dengan data fitur. "
                    f"Dimensi SHAP: {shap_values.shape}, "
                    f"dimensi data: {X_shap.shape}."
                )

            # Menyimpan hasil SHAP
            st.session_state["shap_global_values"] = shap_values

            st.session_state["shap_global_data"] = X_shap

            st.session_state["shap_global_features"] = feature_names

            st.session_state["shap_global_done"] = True

        st.success(
            "Analisis SHAP Global berhasil dilakukan!"
        )

except Exception as e:

    st.error(
        f"Terjadi kesalahan pada proses SHAP: {e}"
    )

# =========================================================
# MENAMPILKAN HASIL SHAP GLOBAL
# =========================================================

if st.session_state.get("shap_global_done", False):

    shap_values = st.session_state["shap_global_values"]

    X_shap = st.session_state["shap_global_data"]

    feature_names = st.session_state["shap_global_features"]

    # =====================================================
    # 3. MENGHITUNG SHAP FEATURE IMPORTANCE
    # =====================================================

    st.divider()

    st.subheader("3. SHAP Feature Importance")

    # Rata-rata nilai absolut SHAP
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean Absolute SHAP": mean_abs_shap
    })

    importance_df = importance_df.sort_values(
        by="Mean Absolute SHAP",
        ascending=False
    ).reset_index(drop=True)

    importance_df["Ranking"] = (
        np.arange(1, len(importance_df) + 1)
    )

    importance_df = importance_df[
        ["Ranking", "Feature", "Mean Absolute SHAP"]
    ]

    st.write("""
    Nilai Mean Absolute SHAP menunjukkan rata-rata besarnya
    kontribusi suatu fitur terhadap output prediksi model.
    Semakin besar nilainya, semakin tinggi tingkat kepentingan
    fitur tersebut dalam model.
    """)

    # =====================================================
    # 4. VISUALISASI FEATURE IMPORTANCE
    # =====================================================

    top_n = min(15, len(importance_df))

    top_features = importance_df.head(top_n).sort_values(
        by="Mean Absolute SHAP",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.barh(
        top_features["Feature"],
        top_features["Mean Absolute SHAP"]
    )

    ax.set_title(
        "Global Feature Importance (SHAP)",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Mean Absolute SHAP Value")
    ax.set_ylabel("Features")

    ax.grid(
        axis="x",
        alpha=0.3
    )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # =====================================================
    # 5. SHAP SUMMARY BAR PLOT
    # =====================================================

    st.divider()

    st.subheader("4. SHAP Summary Bar Plot")

    st.write("""
    Summary Bar Plot memperlihatkan urutan fitur berdasarkan
    rata-rata nilai absolut SHAP. Visualisasi ini membantu
    mengidentifikasi fitur yang paling berpengaruh terhadap
    prediksi churn pelanggan.
    """)

    fig = plt.figure(figsize=(9, 6))

    shap.summary_plot(
        shap_values,
        X_shap,
        plot_type="bar",
        max_display=15,
        show=False
    )

    plt.title(
        "SHAP Summary Bar Plot",
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()

    st.pyplot(fig, clear_figure=True)
    plt.close("all")

    # =====================================================
    # 6. SHAP SUMMARY BEESWARM PLOT
    # =====================================================

    st.divider()

    st.subheader("5. SHAP Summary Beeswarm Plot")

    st.write("""
    Beeswarm Plot menunjukkan distribusi nilai SHAP setiap fitur.
    Warna menunjukkan nilai fitur, sedangkan posisi titik pada
    sumbu horizontal menunjukkan arah dan besarnya kontribusi
    fitur terhadap output prediksi model.
    """)

    fig = plt.figure(figsize=(10, 7))

    shap.summary_plot(
        shap_values,
        X_shap,
        max_display=15,
        show=False
    )

    plt.title(
        "SHAP Summary Beeswarm Plot",
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()

    st.pyplot(fig, clear_figure=True)
    plt.close("all")

    # =====================================================
    # 7. TABEL HASIL SHAP
    # =====================================================

    st.divider()

    st.subheader("6. Tabel Hasil SHAP Global")

    st.dataframe(
        importance_df.style.format({
            "Mean Absolute SHAP": "{:.6f}"
        }),
        use_container_width=True
    )

    # =====================================================
    # 8. DOWNLOAD HASIL SHAP
    # =====================================================

    csv = importance_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download SHAP Feature Importance",
        data=csv,
        file_name="shap_global_importance.csv",
        mime="text/csv",
        use_container_width=True
    )

    # =====================================================
    # 9. KESIMPULAN
    # =====================================================

    st.divider()

    st.subheader("7. Ringkasan Interpretasi")

    if len(importance_df) > 0:

        top_feature = importance_df.iloc[0]["Feature"]

        top_value = importance_df.iloc[0]["Mean Absolute SHAP"]

        st.markdown(f"""
        Berdasarkan hasil analisis SHAP Global, fitur yang memiliki
        tingkat kepentingan tertinggi adalah **{top_feature}**,
        dengan nilai Mean Absolute SHAP sebesar
        **{top_value:.6f}**.

        Hasil ini menunjukkan bahwa fitur tersebut memiliki
        kontribusi absolut paling besar terhadap output prediksi
        model XGBoost pada data yang dianalisis.

        Hasil SHAP Global selanjutnya dapat digunakan sebagai dasar
        untuk memahami faktor-faktor yang berhubungan dengan
        prediksi churn pelanggan dan mendukung penyusunan strategi
        retensi pelanggan.
        """)

    st.caption(
        "Catatan: Feature importance berdasarkan nilai absolut SHAP "
        "menunjukkan besarnya pengaruh, bukan arah pengaruh."
    )

else:

    st.info(
        "Hasil SHAP Global belum tersedia. "
        "Klik tombol 'Jalankan Analisis SHAP Global' untuk memulai."
    )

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

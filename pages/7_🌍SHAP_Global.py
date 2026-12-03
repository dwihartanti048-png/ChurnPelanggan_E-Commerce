
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from scipy import sparse

# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="SHAP Global Analysis",
    page_icon="🌍",
    layout="wide"
)

# =========================================================
# 2. HEADER
# =========================================================

st.markdown("""
    <div style="
        background: linear-gradient(90deg, #123B68, #2874A6);
        padding: 22px;
        border-radius: 12px;
        margin-bottom: 20px;
    ">
        <h1 style="color:white; margin:0;">
            🌍 SHAP Global Analysis
        </h1>
        <p style="color:#EAF2F8; margin:5px 0 0 0;">
            Analisis kontribusi fitur terhadap prediksi
            churn pelanggan menggunakan SHAP.
        </p>
    </div>
""", unsafe_allow_html=True)

st.write(
    "Halaman ini digunakan untuk mengetahui fitur-fitur "
    "yang paling berpengaruh terhadap prediksi churn pelanggan "
    "berdasarkan model XGBoost yang telah dilatih."
)

# =========================================================
# 3. CEK STATUS TRAINING DAN DATA TESTING
# =========================================================

if not st.session_state.get("training_done", False):
    st.warning(
        "Model belum dilatih. Silakan lakukan proses Training terlebih dahulu."
    )
    st.stop()

if not st.session_state.get("split_done", False):
    st.warning(
        "Data Train-Test Split belum tersedia. "
        "Silakan lakukan pembagian data terlebih dahulu."
    )
    st.stop()

# =========================================================
# 4. AMBIL MODEL DAN DATA TESTING
# =========================================================

final_model = st.session_state.get("final_model")
X_test = st.session_state.get("X_test")

if final_model is None:
    st.error(
        "Final model tidak ditemukan. Silakan ulangi proses Training."
    )
    st.stop()

if X_test is None or len(X_test) == 0:
    st.error("Data testing tidak ditemukan atau kosong.")
    st.stop()

# =========================================================
# 5. INFORMASI MODEL DAN DATA
# =========================================================

st.subheader("1. Informasi Analisis SHAP")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Jumlah Data Testing",
        f"{len(X_test):,}"
    )

with col2:
    st.metric(
        "Jumlah Fitur Awal",
        X_test.shape[1]
    )

with col3:
    st.metric(
        "Model",
        "XGBoost"
    )

st.divider()

# =========================================================
# 6. MEMERIKSA KOMPONEN PIPELINE
# =========================================================

if not hasattr(final_model, "named_steps"):
    st.error(
        "Model tidak memiliki struktur Pipeline. "
        "Periksa kembali halaman Training."
    )
    st.stop()

named_steps = final_model.named_steps

if "preprocessor" not in named_steps:
    st.error(
        "Komponen preprocessor tidak ditemukan pada pipeline model."
    )
    st.stop()

if "xgb" not in named_steps:
    st.error(
        "Komponen XGBoost dengan nama 'xgb' tidak ditemukan "
        "pada pipeline model."
    )
    st.stop()

preprocessor = named_steps["preprocessor"]
xgb_model = named_steps["xgb"]

# =========================================================
# 7. FUNGSI MENGAMBIL NAMA FITUR
# =========================================================

def get_feature_names(preprocessor, X_test):

    try:
        feature_names = preprocessor.get_feature_names_out()

        feature_names = [
            str(name).replace("num__", "").replace("cat__", "")
            for name in feature_names
        ]

    except Exception:
        feature_names = list(X_test.columns)

    return feature_names


# =========================================================
# 8. PROSES SHAP GLOBAL
# =========================================================

st.subheader("2. Proses Perhitungan SHAP")

st.write(
    "Perhitungan SHAP menggunakan data testing yang sama "
    "dengan tahap Evaluation. Data testing terlebih dahulu "
    "ditransformasikan menggunakan preprocessor dari model final."
)

if st.button(
    "🚀 Jalankan Analisis SHAP Global",
    type="primary",
    use_container_width=True
):

    try:

        with st.spinner(
            "Sedang menghitung nilai SHAP. Mohon tunggu..."
        ):

            # -------------------------------------------------
            # TRANSFORMASI DATA TESTING
            # -------------------------------------------------

            X_test_transformed = preprocessor.transform(X_test)

            # Mengubah sparse matrix menjadi array
            if sparse.issparse(X_test_transformed):
                X_test_transformed = X_test_transformed.toarray()

            X_test_transformed = np.asarray(
                X_test_transformed,
                dtype=float
            )

            # -------------------------------------------------
            # NAMA FITUR HASIL PREPROCESSING
            # -------------------------------------------------

            feature_names = get_feature_names(
                preprocessor,
                X_test
            )

            if X_test_transformed.shape[1] != len(feature_names):
                raise ValueError(
                    "Jumlah fitur hasil preprocessing tidak sama "
                    "dengan jumlah nama fitur. Periksa konfigurasi "
                    "preprocessing pada pipeline."
                )

            # -------------------------------------------------
            # MEMBUAT TREE EXPLAINER
            # -------------------------------------------------

            explainer = shap.TreeExplainer(
                xgb_model
            )

            # -------------------------------------------------
            # MENGHITUNG NILAI SHAP
            # -------------------------------------------------

            shap_result = explainer.shap_values(
                X_test_transformed,
                check_additivity=False
            )

            # -------------------------------------------------
            # MENANGANI FORMAT OUTPUT SHAP
            # -------------------------------------------------

            if isinstance(shap_result, list):

                # Untuk output berbentuk list per kelas,
                # gunakan kelas positif Churn (kelas 1).
                if len(shap_result) > 1:
                    shap_values = np.asarray(shap_result[1])
                else:
                    shap_values = np.asarray(shap_result[0])

            else:
                shap_values = np.asarray(shap_result)

            # Menangani output SHAP dengan dimensi tambahan
            if shap_values.ndim == 3:

                # Format umum: jumlah data, fitur, kelas
                if shap_values.shape[2] > 1:
                    shap_values = shap_values[:, :, 1]
                else:
                    shap_values = shap_values[:, :, 0]

            if shap_values.ndim != 2:
                raise ValueError(
                    "Format nilai SHAP tidak sesuai. "
                    "Diharapkan array dua dimensi "
                    "(jumlah data x jumlah fitur)."
                )

            if shap_values.shape[1] != X_test_transformed.shape[1]:
                raise ValueError(
                    "Dimensi nilai SHAP tidak sesuai dengan "
                    "jumlah fitur hasil preprocessing."
                )

            # -------------------------------------------------
            # MENGHITUNG SHAP GLOBAL IMPORTANCE
            # -------------------------------------------------

            mean_abs_shap = np.mean(
                np.abs(shap_values),
                axis=0
            )

            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Mean Absolute SHAP": mean_abs_shap
            })

            importance_df = importance_df.sort_values(
                by="Mean Absolute SHAP",
                ascending=False
            ).reset_index(drop=True)

            # -------------------------------------------------
            # MENYIMPAN HASIL SHAP KE SESSION STATE
            # -------------------------------------------------

            st.session_state["shap_global_values"] = shap_values

            st.session_state["shap_global_data"] = (
                X_test_transformed
            )

            st.session_state["shap_global_features"] = (
                feature_names
            )

            st.session_state["shap_global_importance"] = (
                importance_df
            )

            st.session_state["shap_global_expected_value"] = (
                explainer.expected_value
            )

            st.session_state["shap_global_done"] = True

        st.success(
            "Analisis SHAP Global berhasil dilakukan!"
        )

    except Exception as e:

        st.session_state["shap_global_done"] = False

        st.error(
            f"Terjadi kesalahan saat analisis SHAP: {e}"
        )

# =========================================================
# 9. MENAMPILKAN HASIL SHAP GLOBAL
# =========================================================

if st.session_state.get("shap_global_done", False):

    shap_values = st.session_state.get(
        "shap_global_values"
    )

    X_test_transformed = st.session_state.get(
        "shap_global_data"
    )

    feature_names = st.session_state.get(
        "shap_global_features"
    )

    importance_df = st.session_state.get(
        "shap_global_importance"
    )

    if (
        shap_values is None
        or X_test_transformed is None
        or feature_names is None
        or importance_df is None
    ):
        st.warning(
            "Hasil SHAP tidak lengkap. "
            "Silakan jalankan analisis SHAP Global kembali."
        )
        st.stop()

    st.divider()

    # =====================================================
    # 10. RINGKASAN HASIL SHAP
    # =====================================================

    st.subheader("3. Ringkasan Hasil SHAP")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Jumlah Data Dianalisis",
            f"{shap_values.shape[0]:,}"
        )

    with col2:
        st.metric(
            "Jumlah Fitur",
            f"{shap_values.shape[1]:,}"
        )

    with col3:
        st.metric(
            "Fitur Paling Berpengaruh",
            importance_df.iloc[0]["Feature"]
        )

    st.write(
        "Nilai Mean Absolute SHAP menunjukkan rata-rata "
        "besarnya kontribusi suatu fitur terhadap output model "
        "pada seluruh data testing."
    )

    # =====================================================
    # 11. SHAP FEATURE IMPORTANCE
    # =====================================================

    st.divider()
    st.subheader("4. SHAP Feature Importance")

    st.write(
        "Grafik berikut menunjukkan urutan fitur berdasarkan "
        "rata-rata nilai absolut SHAP. Semakin besar nilainya, "
        "semakin besar kontribusi fitur terhadap output prediksi model."
    )

    top_n = st.slider(
        "Jumlah fitur yang ditampilkan",
        min_value=5,
        max_value=len(importance_df),
        value=min(10, len(importance_df)),
        step=1
    )

    top_features = importance_df.head(top_n).copy()

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.barh(
        top_features["Feature"][::-1],
        top_features["Mean Absolute SHAP"][::-1]
    )

    ax.set_title(
        "Global Feature Importance - SHAP",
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
    # 12. SHAP SUMMARY PLOT (BEESWARM)
    # =====================================================

    st.divider()
    st.subheader("5. SHAP Summary Plot")

    st.write(
        "Summary Plot memperlihatkan distribusi nilai SHAP "
        "setiap fitur pada seluruh data testing. Posisi titik "
        "menunjukkan kontribusi fitur terhadap output model, "
        "sedangkan warna menunjukkan nilai fitur."
    )

    try:

        fig, ax = plt.subplots(figsize=(10, 7))

        shap.summary_plot(
            shap_values,
            X_test_transformed,
            feature_names=feature_names,
            max_display=top_n,
            show=False
        )

        plt.tight_layout()

        st.pyplot(plt.gcf())
        plt.close()

    except Exception as e:

        st.warning(
            f"Summary Plot tidak dapat ditampilkan: {e}"
        )

    # =====================================================
    # 13. SHAP SUMMARY BAR PLOT
    # =====================================================

    st.divider()
    st.subheader("6. SHAP Summary Bar Plot")

    st.write(
        "Grafik ini menampilkan rata-rata nilai absolut SHAP "
        "untuk setiap fitur dan digunakan untuk membandingkan "
        "tingkat kontribusi fitur secara global."
    )

    try:

        shap.summary_plot(
            shap_values,
            X_test_transformed,
            feature_names=feature_names,
            plot_type="bar",
            max_display=top_n,
            show=False
        )

        plt.tight_layout()

        st.pyplot(plt.gcf())
        plt.close()

    except Exception as e:

        st.warning(
            f"SHAP Bar Plot tidak dapat ditampilkan: {e}"
        )

    # =====================================================
    # 14. TABEL FEATURE IMPORTANCE
    # =====================================================

    st.divider()
    st.subheader("7. Tabel Global Feature Importance")

    importance_display = importance_df.copy()

    importance_display.insert(
        0,
        "Rank",
        range(1, len(importance_display) + 1)
    )

    st.dataframe(
        importance_display.style.format({
            "Mean Absolute SHAP": "{:.6f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # =====================================================
    # 15. DOWNLOAD HASIL SHAP
    # =====================================================

    st.divider()
    st.subheader("8. Download Hasil Analisis SHAP")

    csv = importance_display.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download SHAP Global Importance (CSV)",
        data=csv,
        file_name="shap_global_importance.csv",
        mime="text/csv",
        use_container_width=True
    )

    # =====================================================
    # 16. INTERPRETASI HASIL
    # =====================================================

    st.divider()
    st.subheader("9. Interpretasi Hasil SHAP Global")

    top_feature = importance_df.iloc[0]["Feature"]
    top_value = importance_df.iloc[0]["Mean Absolute SHAP"]

    st.markdown(f"""
    Berdasarkan hasil analisis SHAP Global, fitur dengan
    kontribusi terbesar terhadap output prediksi model adalah
    **{top_feature}**, dengan nilai Mean Absolute SHAP sebesar
    **{top_value:.6f}**.

    Nilai tersebut menunjukkan bahwa fitur tersebut memiliki
    kontribusi rata-rata paling besar terhadap output model
    dibandingkan fitur lainnya pada data testing yang dianalisis.

    Perlu diperhatikan bahwa Mean Absolute SHAP hanya menunjukkan
    besarnya kontribusi fitur, bukan arah pengaruhnya. Untuk
    mengetahui apakah nilai fitur meningkatkan atau menurunkan
    output prediksi churn, perlu diperhatikan Summary Plot dan
    analisis SHAP Local.
    """)

else:

    st.info(
        "Hasil analisis SHAP Global belum tersedia. "
        "Klik tombol 'Jalankan Analisis SHAP Global' untuk memulai."
    )

# =========================================================
# 17. FOOTER
# =========================================================

st.divider()

st.markdown("""
    <div style="text-align:center; color:gray; padding:10px;">
        Customer Churn Prediction using XGBoost and SHAP
        <br>
        © 2026
    </div>
""", unsafe_allow_html=True)

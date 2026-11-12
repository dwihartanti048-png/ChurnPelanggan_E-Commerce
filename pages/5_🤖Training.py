
import os
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime
from sklearn.base import clone


# ======================================================
# PAGE CONFIG
# ======================================================

st.set_page_config(
    page_title="Training Model",
    page_icon="🤖",
    layout="wide"
)


# ======================================================
# LOAD CSS
# ======================================================

def load_css():
    try:
        with open("assets/style.css", encoding="utf-8") as f:
            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )
    except FileNotFoundError:
        pass


load_css()


# ======================================================
# HERO
# ======================================================

st.markdown("""
<div style="
background:linear-gradient(90deg,#0F4C81,#1565C0);
padding:35px;
border-radius:20px;
color:white;
margin-bottom:25px;
">
<h1>🤖 Model Training</h1>
<p style="font-size:18px;">
Pelatihan model XGBoost berdasarkan hasil optimasi
hyperparameter untuk menghasilkan model final
prediksi customer churn.
</p>
</div>
""", unsafe_allow_html=True)


# ======================================================
# CHECK REQUIRED DATA
# ======================================================

required_keys = [
    "X_train",
    "y_train",
    "final_grid_search",
    "selected_model",
    "best_params"
]

missing_keys = [
    key for key in required_keys
    if key not in st.session_state
]

if missing_keys:
    st.warning(
        "Hasil optimasi belum tersedia. "
        "Selesaikan menu Train-Test Split dan "
        "Hyperparameter Tuning terlebih dahulu."
    )
    st.stop()


X_train = st.session_state["X_train"].copy()
y_train = st.session_state["y_train"].copy()

final_grid = st.session_state["final_grid_search"]
selected_model = st.session_state["selected_model"]
best_params = st.session_state["best_params"]


# ======================================================
# MODEL INFORMATION
# ======================================================

st.markdown("## 📋 Informasi Model")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "Jumlah Data Training",
        f"{len(X_train):,}"
    )

with c2:
    st.metric(
        "Jumlah Fitur Input",
        X_train.shape[1]
    )

with c3:
    st.metric(
        "Best F1-Score CV",
        f"{final_grid.best_score_:.4f}"
    )

st.info(f"Model terpilih: **{selected_model}**")


# ======================================================
# BEST HYPERPARAMETERS
# ======================================================

st.markdown("---")
st.markdown("## 🎯 Hyperparameter Terbaik")

params_df = pd.DataFrame(
    list(best_params.items()),
    columns=["Hyperparameter", "Nilai"]
)

st.dataframe(
    params_df,
    use_container_width=True,
    hide_index=True
)


# ======================================================
# TRAIN FINAL MODEL
# ======================================================

st.markdown("---")
st.markdown("## 🚀 Pelatihan Model Final")

st.write(
    """
    Model final dibuat menggunakan konfigurasi terbaik
    dari GridSearchCV. Pipeline mencakup preprocessing,
    dan jika terpilih, SMOTENC hanya diterapkan pada data
    training. Data testing tidak digunakan dalam pelatihan.
    """
)

if st.button(
    "🚀 Latih dan Simpan Model Final",
    use_container_width=True
):

    try:
        with st.spinner("Melatih model final..."):

            # Ambil estimator dengan konfigurasi terbaik.
            # Clone agar eksperimen GridSearchCV tetap utuh.
            final_model = clone(final_grid.best_estimator_)

            # Fit ulang pada seluruh data training.
            # Pipeline akan menjalankan preprocessing dan,
            # bila dipilih, SMOTENC pada data training saja.
            final_model.fit(X_train, y_train)

            # Buat folder penyimpanan jika belum ada.
            os.makedirs("models", exist_ok=True)

            # Simpan pipeline lengkap, bukan hanya XGBoost.
            model_path = os.path.join(
                "models",
                "final_model.joblib"
            )

            joblib.dump(final_model, model_path)

            # Simpan informasi eksperimen.
            metadata = {
                "selected_model": selected_model,
                "best_params": best_params,
                "best_cv_f1": float(final_grid.best_score_),
                "training_rows": int(len(X_train)),
                "training_features": list(X_train.columns),
                "trained_at": datetime.now().isoformat(
                    timespec="seconds"
                )
            }

            joblib.dump(
                metadata,
                os.path.join("models", "training_metadata.joblib")
            )

            # Simpan di session untuk menu berikutnya.
            st.session_state["final_model"] = final_model
            st.session_state["model_metadata"] = metadata
            st.session_state["model_path"] = model_path

            # Hapus hasil downstream lama.
            for key in [
                "evaluation_results",
                "shap_values",
                "prediction_results"
            ]:
                st.session_state.pop(key, None)

        st.success("Model final berhasil dilatih dan disimpan.")

    except Exception as e:
        st.error(f"Training gagal: {e}")


# ======================================================
# TRAINING RESULT
# ======================================================

if "final_model" in st.session_state:

    final_model = st.session_state["final_model"]
    metadata = st.session_state["model_metadata"]

    st.markdown("---")
    st.markdown("## ✅ Status Model Final")

    c1, c2 = st.columns(2)

    with c1:
        st.success("Model siap digunakan.")

        st.write(f"**Model:** {metadata['selected_model']}")
        st.write(
            f"**Data training:** "
            f"{metadata['training_rows']:,} baris"
        )
        st.write(
            f"**F1-score CV:** "
            f"{metadata['best_cv_f1']:.4f}"
        )

    with c2:
        st.info("Informasi penyimpanan")

        st.write(
            f"**Lokasi:** `{st.session_state['model_path']}`"
        )
        st.write(
            f"**Waktu training:** {metadata['trained_at']}"
        )

    # ==================================================
    # FEATURE IMPORTANCE
    # ==================================================

    st.markdown("---")
    st.markdown("## 📊 Feature Importance")

    try:
        xgb_model = final_model.named_steps["xgb"]

        # Nama fitur setelah preprocessing.
        feature_names = (
            final_model.named_steps["preprocessor"]
            .get_feature_names_out()
        )

        importances = xgb_model.feature_importances_

        if len(feature_names) != len(importances):
            st.warning(
                "Jumlah nama fitur tidak sama dengan "
                "jumlah feature importance. "
                "Periksa pipeline dan representasi fitur."
            )
        else:
            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importances
            }).sort_values(
                "Importance",
                ascending=False
            )

            st.dataframe(
                importance_df,
                use_container_width=True,
                hide_index=True
            )

            top_n = min(10, len(importance_df))

            fig, ax = plt.subplots(figsize=(9, 5))

            plot_df = importance_df.head(top_n).sort_values(
                "Importance",
                ascending=True
            )

            ax.barh(
                plot_df["Feature"],
                plot_df["Importance"]
            )

            ax.set_title("Top Feature Importance - XGBoost")
            ax.set_xlabel("Importance")
            ax.set_ylabel("Feature")

            fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.download_button(
                "📥 Download Feature Importance",
                data=importance_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="feature_importance.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.warning(
            f"Feature importance belum dapat ditampilkan: {e}"
        )

    st.markdown("---")

    st.success(
        """
        Training selesai. Pipeline final telah disimpan
        dan dapat digunakan pada menu Evaluation,
        SHAP Global, SHAP Local, dan Prediction.
        """
    )
ss
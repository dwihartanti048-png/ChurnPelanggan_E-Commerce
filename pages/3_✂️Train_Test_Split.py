
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.base import clone

st.set_page_config(
    page_title="Train-Test Split",
    page_icon="✂️",
    layout="wide"
)

st.title("✂️ Train-Test Split")
st.write(
    "Pembagian data dilakukan sebelum preprocessing "
    "untuk mencegah data leakage."
)

if (
    "X_raw" not in st.session_state
    or "y_raw" not in st.session_state
    or "preprocessor_config" not in st.session_state
):
    st.warning(
        "Silakan siapkan data terlebih dahulu "
        "pada menu Preprocessing."
    )
    st.stop()

X = st.session_state["X_raw"]
y = st.session_state["y_raw"]
preprocessor_config = st.session_state["preprocessor_config"]

test_size = st.selectbox(
    "Proporsi Data Testing",
    options=[0.2, 0.25, 0.3],
    index=0,
    format_func=lambda x: f"{int(x * 100)}%"
)

random_state = st.number_input(
    "Random State",
    min_value=0,
    value=42,
    step=1
)

if st.button("🚀 Jalankan Train-Test Split",
             use_container_width=True):

    # 1. Bagi data mentah terlebih dahulu
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=int(random_state),
        stratify=y
    )

    # 2. Fit preprocessing hanya pada training
    preprocessor = clone(preprocessor_config)

    X_train_array = preprocessor.fit_transform(X_train)

    # 3. Testing hanya ditransformasi
    X_test_array = preprocessor.transform(X_test)

    # 4. Pertahankan nama fitur hasil transformasi
    feature_names = preprocessor.get_feature_names_out()

    X_train_processed = pd.DataFrame(
        X_train_array,
        columns=feature_names,
        index=X_train.index
    )

    X_test_processed = pd.DataFrame(
        X_test_array,
        columns=feature_names,
        index=X_test.index
    )

    # 5. Simpan hasil untuk menu berikutnya
    st.session_state["X_train"] = X_train
    st.session_state["X_test"] = X_test
    st.session_state["y_train"] = y_train
    st.session_state["y_test"] = y_test

    st.session_state["X_train_processed"] = X_train_processed
    st.session_state["X_test_processed"] = X_test_processed

    st.session_state["preprocessor"] = preprocessor
    st.session_state["feature_names"] = feature_names

    st.session_state["split_random_state"] = int(random_state)
    st.session_state["test_size"] = test_size

    # Hapus artefak model lama bila pembagian diulang
    for key in [
        "best_model",
        "final_model",
        "evaluation_results",
        "shap_values"
    ]:
        st.session_state.pop(key, None)

    st.success("Train-Test Split dan preprocessing berhasil.")

if "X_train_processed" in st.session_state:

    X_train_processed = st.session_state["X_train_processed"]
    X_test_processed = st.session_state["X_test_processed"]

    c1, c2, c3 = st.columns(3)

    c1.metric("Data Training", len(X_train_processed))
    c2.metric("Data Testing", len(X_test_processed))
    c3.metric("Jumlah Fitur", X_train_processed.shape[1])

    st.subheader("Preview Data Training")
    st.dataframe(
        X_train_processed.head(10),
        use_container_width=True
    )

    st.subheader("Preview Data Testing")
    st.dataframe(
        X_test_processed.head(10),
        use_container_width=True
    )

    st.info(
        "Gunakan X_train_processed dan y_train untuk "
        "pelatihan serta validasi silang. Gunakan "
        "X_test_processed dan y_test untuk evaluasi akhir."
    )

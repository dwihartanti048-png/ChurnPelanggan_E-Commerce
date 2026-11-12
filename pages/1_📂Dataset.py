import streamlit as st
import pandas as pd
import plotly.express as px


# ======================================================
# PAGE CONFIG
# ======================================================

st.set_page_config(
    page_title="Dataset",
    page_icon="📂",
    layout="wide"
)


# ======================================================
# LOAD CSS
# ======================================================

def load_css():

    with open("assets/style.css") as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )


load_css()


# ======================================================
# DATASET CONFIGURATION
# ======================================================

TARGET = "Churn"

IDENTIFIER = "CustomerID"


# Numerical features
NUMERICAL_FEATURES = [

    "Tenure",
    "CityTier",
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "NumberOfAddress",
    "Complain",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount"

]


# Categorical features
CATEGORICAL_FEATURES = [

    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus"

]


# Semua kolom yang diharapkan
EXPECTED_COLUMNS = (

    [IDENTIFIER]

    + NUMERICAL_FEATURES

    + CATEGORICAL_FEATURES

    + [TARGET]

)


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

<h1>📂 Dataset Management</h1>

<p style="font-size:18px;">

Upload dataset Customer Churn yang akan digunakan
dalam proses preprocessing, train-test split,
optimasi hyperparameter, training XGBoost,
evaluasi, SHAP, dan prediksi churn.

</p>

</div>
""", unsafe_allow_html=True)


# ======================================================
# UPLOAD DATASET
# ======================================================

st.markdown("## 📤 Upload Dataset")

uploaded_file = st.file_uploader(
    "Pilih file dataset Customer Churn",
    type=["csv"],
    help="Upload dataset Customer Churn dalam format CSV."
)


# ======================================================
# READ DATASET
# ======================================================

if uploaded_file is not None:

    try:

        uploaded_file.seek(0)

        df = pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python"
        )

    except Exception:

        uploaded_file.seek(0)

        df = pd.read_csv(
            uploaded_file,
            sep=";"
        )


    # ==================================================
    # HANDLE SINGLE COLUMN
    # ==================================================

    if df.shape[1] == 1:

        uploaded_file.seek(0)

        df = pd.read_csv(
            uploaded_file,
            sep=";"
        )


    # ==================================================
    # SAVE DATASET TO SESSION STATE
    # ==================================================

    st.session_state["dataset"] = df


    # ==================================================
    # SUCCESS MESSAGE
    # ==================================================

    st.success(
        "✅ Dataset berhasil diupload."
    )


    # ==================================================
    # DATASET VALIDATION
    # ==================================================

    st.markdown("## 🔎 Dataset Validation")


    # Kolom yang seharusnya ada
    missing_columns = [

        col

        for col in EXPECTED_COLUMNS

        if col not in df.columns

    ]


    # Kolom tambahan
    extra_columns = [

        col

        for col in df.columns

        if col not in EXPECTED_COLUMNS

    ]


    if len(missing_columns) == 0:

        st.success(
            "✅ Struktur dataset sesuai dengan "
            "dataset yang digunakan dalam pemodelan."
        )

    else:

        st.error(
            "❌ Struktur dataset belum sesuai "
            "dengan model penelitian."
        )

        st.write("### Kolom yang tidak ditemukan:")

        for col in missing_columns:

            st.write(f"- {col}")


    # Jika ada kolom tambahan
    if len(extra_columns) > 0:

        st.warning(
            "⚠ Terdapat kolom tambahan yang tidak "
            "digunakan dalam pemodelan."
        )

        st.write("### Kolom tambahan:")

        for col in extra_columns:

            st.write(f"- {col}")


    # ==================================================
    # DATASET SUMMARY
    # ==================================================

    st.write("")

    c1, c2, c3, c4 = st.columns(4)


    with c1:

        st.info(f"""
### 📄 Rows

# {df.shape[0]}
""")


    with c2:

        st.info(f"""
### 📑 Columns

# {df.shape[1]}
""")


    with c3:

        st.warning(f"""
### ⚠ Missing

# {df.isnull().sum().sum()}
""")


    with c4:

        st.success(f"""
### 🔁 Duplicate

# {df.duplicated().sum()}
""")


    # ==================================================
    # DATASET PREVIEW
    # ==================================================

    st.markdown("## 👀 Preview Dataset")

    st.caption(
        "Menampilkan 10 data pertama dari dataset."
    )


    st.dataframe(
        df.head(10),
        use_container_width=True,
        height=350
    )


    # ==================================================
    # DATA TYPE
    # ==================================================

    left, right = st.columns(2)


    with left:

        st.markdown("## 📋 Data Type")


        dtype = pd.DataFrame({

            "Column": df.columns,

            "Data Type":
                df.dtypes.astype(str)

        })


        st.dataframe(
            dtype,
            use_container_width=True,
            height=350
        )


    # ==================================================
    # MISSING VALUE
    # ==================================================

    with right:

        st.markdown("## ⚠ Missing Value")


        missing = pd.DataFrame({

            "Column": df.columns,

            "Missing":
                df.isnull().sum(),

            "Percentage (%)":

                round(
                    df.isnull().sum()
                    / len(df) * 100,
                    2
                )

        })


        st.dataframe(
            missing,
            use_container_width=True,
            height=350
        )


    # ==================================================
    # TARGET DISTRIBUTION
    # ==================================================

    left, right = st.columns(2)


    with left:

        if TARGET in df.columns:

            st.markdown(
                "## 📈 Target Distribution"
            )


            target = (

                df[TARGET]

                .value_counts()

                .reset_index()

            )


            target.columns = [

                "Churn",
                "Total"

            ]


            fig = px.pie(

                target,

                names="Churn",

                values="Total",

                hole=0.55,

                color_discrete_sequence=[

                    "#1565C0",
                    "#FF7043"

                ]

            )


            fig.update_layout(

                height=450,

                margin=dict(

                    l=20,
                    r=20,
                    t=40,
                    b=20

                )

            )


            st.plotly_chart(

                fig,

                use_container_width=True

            )


    # ==================================================
    # DESCRIPTIVE STATISTICS
    # ==================================================

    with right:

        st.markdown(
            "## 📊 Descriptive Statistics"
        )


        st.dataframe(

            df.describe(
                include="all"
            ),

            use_container_width=True,

            height=450

        )


    # ==================================================
    # FEATURE INFORMATION
    # ==================================================

    st.markdown(
        "## 🧩 Feature Information"
    )


    feature_info = pd.DataFrame({

        "Feature":

            NUMERICAL_FEATURES
            + CATEGORICAL_FEATURES,

        "Type":

            (
                ["Numerical"]
                * len(NUMERICAL_FEATURES)
            )

            +

            (
                ["Categorical"]
                * len(CATEGORICAL_FEATURES)
            )

    })


    st.dataframe(

        feature_info,

        use_container_width=True,

        hide_index=True

    )


    # ==================================================
    # MODEL TARGET INFORMATION
    # ==================================================

    st.markdown(
        "## 🎯 Target Information"
    )


    if TARGET in df.columns:

        target_count = (
            df[TARGET]
            .value_counts()
            .sort_index()
        )


        col1, col2 = st.columns(2)


        with col1:

            st.metric(
                "Non-Churn (0)",
                target_count.get(0, 0)
            )


        with col2:

            st.metric(
                "Churn (1)",
                target_count.get(1, 0)
            )


    # ==================================================
    # IDENTIFIER INFORMATION
    # ==================================================

    st.markdown(
        "## 🆔 Identifier"
    )


    if IDENTIFIER in df.columns:

        st.info(
            "CustomerID digunakan sebagai identifier "
            "pelanggan dan tidak digunakan sebagai "
            "fitur input model XGBoost."
        )


    # ==================================================
    # DOWNLOAD DATASET
    # ==================================================

    st.write("")

    st.download_button(

        label="📥 Download Dataset",

        data=df.to_csv(
            index=False
        ),

        file_name=
            "customer_churn_dataset.csv",

        mime="text/csv"

    )

else:

    # ==================================================
    # INITIAL INFORMATION
    # ==================================================

    st.info(
        "📂 Silakan upload dataset Customer Churn "
        "dalam format CSV untuk memulai."
    )
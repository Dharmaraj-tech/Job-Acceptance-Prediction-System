import streamlit as st
import pandas as pd
import joblib
import os

# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Job Acceptance Prediction System",
    page_icon="💼",
    layout="wide"
)

st.title("💼 Job Acceptance Prediction System")
st.write("Upload candidate data and predict the result.")

# ==============================
# Check Model Files
# ==============================

required_files = [
    "best_model.pkl",
    "scaler.pkl",
    "encoder.pkl"
]

missing = [f for f in required_files if not os.path.exists(f)]

if missing:
    st.error("Model files not found.")
    st.write("Run train.py first.")
    st.stop()

# ==============================
# Load Model
# ==============================

model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("encoder.pkl")

# ==============================
# Dataset Columns
# ==============================

columns = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country"
]

# ==============================
# Sample CSV
# ==============================

sample = pd.DataFrame([
    {
        "age":25,
        "workclass":"Private",
        "fnlwgt":226802,
        "education":"11th",
        "education-num":7,
        "marital-status":"Never-married",
        "occupation":"Machine-op-inspct",
        "relationship":"Own-child",
        "race":"Black",
        "sex":"Male",
        "capital-gain":0,
        "capital-loss":0,
        "hours-per-week":40,
        "native-country":"United-States"
    }
])

csv = sample.to_csv(index=False)

st.download_button(
    "📥 Download Sample CSV",
    csv,
    file_name="sample_candidate.csv",
    mime="text/csv"
)

# ==============================
# Upload CSV
# ==============================

uploaded = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)

if uploaded is not None:

    df = pd.read_csv(uploaded)

    st.subheader("Uploaded Data")

    st.dataframe(df)

    try:

        for col in encoders:

            if col in df.columns:

                le = encoders[col]

                values = list(le.classes_)

                df[col] = df[col].apply(
                    lambda x: x if x in values else values[0]
                )

                df[col] = le.transform(df[col])

        X = scaler.transform(df[columns])

        prediction = model.predict(X)

        probability = model.predict_proba(X)

        result = []

        confidence = []

        for p, prob in zip(prediction, probability):

            if p == 1:
                result.append("Accepted")
            else:
                result.append("Rejected")

            confidence.append(round(max(prob) * 100, 2))

        output = df.copy()

        output["Prediction"] = result

        output["Confidence (%)"] = confidence

        st.success("Prediction Completed")

        st.dataframe(output)

        st.download_button(
            "📥 Download Prediction",
            output.to_csv(index=False),
            "prediction.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(str(e))

# ==============================
# Manual Prediction
# ==============================

st.divider()

st.subheader("Manual Prediction")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 80, 25)
    fnlwgt = st.number_input("Final Weight", value=226802)
    education_num = st.number_input("Education Number", 1, 20, 7)
    capital_gain = st.number_input("Capital Gain", value=0)
    capital_loss = st.number_input("Capital Loss", value=0)
    hours = st.number_input("Hours Per Week", 1, 100, 40)

with col2:

    workclass = st.selectbox(
        "Workclass",
        encoders["workclass"].classes_
    )

    education = st.selectbox(
        "Education",
        encoders["education"].classes_
    )

    marital = st.selectbox(
        "Marital Status",
        encoders["marital-status"].classes_
    )

    occupation = st.selectbox(
        "Occupation",
        encoders["occupation"].classes_
    )

    relationship = st.selectbox(
        "Relationship",
        encoders["relationship"].classes_
    )

    race = st.selectbox(
        "Race",
        encoders["race"].classes_
    )

    sex = st.selectbox(
        "Sex",
        encoders["sex"].classes_
    )

    country = st.selectbox(
        "Country",
        encoders["native-country"].classes_
    )

if st.button("Predict"):

    row = pd.DataFrame([{
        "age": age,
        "workclass": encoders["workclass"].transform([workclass])[0],
        "fnlwgt": fnlwgt,
        "education": encoders["education"].transform([education])[0],
        "education-num": education_num,
        "marital-status": encoders["marital-status"].transform([marital])[0],
        "occupation": encoders["occupation"].transform([occupation])[0],
        "relationship": encoders["relationship"].transform([relationship])[0],
        "race": encoders["race"].transform([race])[0],
        "sex": encoders["sex"].transform([sex])[0],
        "capital-gain": capital_gain,
        "capital-loss": capital_loss,
        "hours-per-week": hours,
        "native-country": encoders["native-country"].transform([country])[0]
    }])

    X = scaler.transform(row)

    pred = model.predict(X)[0]

    prob = model.predict_proba(X)[0]

    confidence = round(max(prob) * 100, 2)

    if pred == 1:
        st.success(f"Prediction: Accepted ({confidence}%)")
    else:
        st.error(f"Prediction: Rejected ({confidence}%)")

st.divider()

st.caption("Job Acceptance Prediction System | Streamlit + Scikit-learn")
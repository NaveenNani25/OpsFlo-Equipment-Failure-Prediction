
import streamlit as st
import pandas as pd
import requests
import zipfile
import io

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.data_preprocessing import preprocess_data
from src.feature_engineering import create_features
from src.train_model import train_models


st.set_page_config(
    page_title="Equipment Failure Prediction",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Equipment Failure Prediction")
st.subheader("AI-Powered Predictive Maintenance Dashboard")

st.write(
    "Predict potential machine failures using Logistic Regression "
    "and Random Forest machine learning models."
)


@st.cache_resource
def load_and_train_models():

    dataset_url = (
        "https://archive.ics.uci.edu/static/public/601/"
        "ai4i+2020+predictive+maintenance+dataset.zip"
    )

    response = requests.get(dataset_url, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_file = next(
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        )

        with archive.open(csv_file) as file:
            df = pd.read_csv(file)

    X, y = preprocess_data(df)
    X = create_features(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = train_models(X_train, y_train)

    metrics = {}

    for name, model in models.items():
        predictions = model.predict(X_test)

        metrics[name] = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            )
        }

    return models, metrics


with st.spinner("Loading dataset and training machine learning models..."):
    try:
        models, metrics = load_and_train_models()
        st.success("Both machine learning models are ready!")
    except Exception as error:
        st.error(f"Could not load or train models: {error}")
        st.stop()


st.divider()
st.header("Enter Machine Operating Conditions")

col1, col2 = st.columns(2)

with col1:
    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temp = st.number_input(
        "Air Temperature [K]",
        min_value=250.0,
        max_value=350.0,
        value=300.0
    )

    process_temp = st.number_input(
        "Process Temperature [K]",
        min_value=250.0,
        max_value=400.0,
        value=310.0
    )

with col2:
    rotational_speed = st.number_input(
        "Rotational Speed [rpm]",
        min_value=500,
        max_value=5000,
        value=1500
    )

    torque = st.number_input(
        "Torque [Nm]",
        min_value=0.0,
        max_value=100.0,
        value=40.0
    )

    tool_wear = st.number_input(
        "Tool Wear [min]",
        min_value=0,
        max_value=500,
        value=100
    )


if st.button("Predict Machine Failure", type="primary"):

    input_df = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    input_df = create_features(input_df)

    st.subheader("Prediction Results")

    result_cols = st.columns(2)

    for index, (name, model) in enumerate(models.items()):

        prediction = int(model.predict(input_df)[0])

        with result_cols[index]:
            st.markdown(f"### {name}")

            if prediction == 1:
                st.error("Potential Machine Failure Detected")
            else:
                st.success("No Failure Predicted")

            if hasattr(model, "predict_proba"):
                probability = model.predict_proba(input_df)[0][1]
                st.metric(
                    "Estimated Failure Probability",
                    f"{probability * 100:.2f}%"
                )

    st.warning(
        "These are model predictions based on the supplied sensor values. "
        "They are not a guarantee of machine safety or a substitute "
        "for industrial inspection."
    )


st.divider()
st.header("Model Performance Comparison")

metrics_df = pd.DataFrame(metrics).T
st.dataframe(
    metrics_df.style.format("{:.4f}"),
    use_container_width=True
)

st.caption(
    "Evaluation metrics are calculated on the held-out test dataset."
)

st.divider()
st.caption("OpsFlo AI Developer Intern Assignment | Task 3")

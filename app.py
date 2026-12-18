
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

bundle = joblib.load("churn_model.pkl")

model = bundle["model"]
scaler = bundle["scaler"]
columns = bundle["columns"]

st.title("AI-Based Customer Churn Prediction")
st.write("Customer Risk and Revenue-at-Risk Analysis")

uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    customer_ids = data["customerID"] if "customerID" in data.columns else pd.Series(
        range(1, len(data) + 1)
    )

    features = data.drop(columns=["customerID", "Churn", "TenureGroup"], errors="ignore")

    encoded = pd.get_dummies(features, drop_first=True, dtype=int)
    encoded = encoded.reindex(columns=columns, fill_value=0)

    scaled = scaler.transform(encoded)

    probabilities = model.predict_proba(scaled)[:, 1]

    results = pd.DataFrame({
        "Customer ID": customer_ids,
        "Monthly Charges": data["MonthlyCharges"],
        "Churn Probability": probabilities
    })

    results["Risk Level"] = pd.cut(
        results["Churn Probability"],
        bins=[-0.001, 0.40, 0.70, 1.0],
        labels=["Low", "Medium", "High"]
    )

    results["Expected Revenue at Risk"] = (
        results["Monthly Charges"] * results["Churn Probability"]
    )

    st.subheader("Customer Risk Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", len(results))
    col2.metric("High-Risk Customers", int((results["Risk Level"] == "High").sum()))
    col3.metric(
        "Expected Monthly Revenue at Risk",
        f"€{results['Expected Revenue at Risk'].sum():,.2f}"
    )

    st.subheader("Risk Distribution")

    risk_counts = results["Risk Level"].value_counts().reindex(
        ["Low", "Medium", "High"], fill_value=0
    )

    st.bar_chart(risk_counts)

    st.subheader("Customer Predictions")

    st.dataframe(
        results.sort_values("Churn Probability", ascending=False),
        use_container_width=True
    )

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Customer Risk Report",
        csv,
        "customer_churn_predictions.csv",
        "text/csv"
    )
else:
    st.info("Upload a customer CSV file to generate churn predictions.")


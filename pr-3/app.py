import streamlit as st




import pandas as pd
import pickle

st.set_page_config(
    page_title="Risk Alert Classifier",
    page_icon="🚨",
    layout="wide"
)


with open("preprocessor.pkl", "rb") as f:
    preprocessor = pickle.load(f)

with open("risk_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("feature_columns.pkl", "rb") as f:
    feature_columns = pickle.load(f)


st.title("🚨 Risk Alert Classifier")
st.write("Machine Learning Based Customer Risk Prediction System")

st.divider()


st.subheader("📁 Upload Customer Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    st.subheader("📊 Customer Data")
    st.dataframe(data.head())

    
    missing_columns = [
        col for col in feature_columns
        if col not in data.columns
    ]

    if missing_columns:
        st.error(f"Missing columns: {missing_columns}")

    else:
    
        X_new = data[feature_columns]

        
        X_processed = preprocessor.transform(X_new)

    
        predictions = model.predict(X_processed)

        
        data["Risk Prediction"] = predictions

        data["Risk Status"] = data["Risk Prediction"].map({
            0: "Low Risk",
            1: "High Risk"
        })

        st.divider()

        st.subheader("📈 Risk Analysis")

        low_risk = (predictions == 0).sum()
        high_risk = (predictions == 1).sum()

        col1, col2 = st.columns(2)

        col1.metric("Low Risk Customers", low_risk)
        col2.metric("High Risk Customers", high_risk)

       
        st.subheader("🎯 Prediction Results")
        st.dataframe(data)

      
        chart_data = pd.DataFrame({
            "Risk Category": ["Low Risk", "High Risk"],
            "Customers": [low_risk, high_risk]
        })

        st.subheader("Risk Distribution")
        st.bar_chart(
            chart_data.set_index("Risk Category")
        )

   
        csv = data.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction Report",
            data=csv,
            file_name="Risk_Predictions.csv",
            mime="text/csv"
        )

st.divider()

st.caption("Risk Alert Classifier | Machine Learning Project")


import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict whether the passenger survived.")

# Load trained model and preprocessor
try:
    model = joblib.load("model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
except FileNotFoundError:
    st.error("model.pkl or preprocessor.pkl is missing. Please train the model first using train.py.")
    st.stop()

st.subheader("Passenger Details")

pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0)
sibsp = st.number_input("Number of Siblings/Spouses Aboard", min_value=0, max_value=10, value=0)
parch = st.number_input("Number of Parents/Children Aboard", min_value=0, max_value=10, value=0)
fare = st.number_input("Fare", min_value=0.0, value=32.0)
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

if st.button("Predict Survival"):
    input_data = pd.DataFrame({
        "Pclass": [pclass],
        "Sex": [sex],
        "Age": [age],
        "SibSp": [sibsp],
        "Parch": [parch],
        "Fare": [fare],
        "Embarked": [embarked]
    })

    try:
        input_processed = preprocessor.transform(input_data)
        prediction = model.predict(input_processed)[0]

        if prediction == 1:
            st.success("✅ Prediction: Passenger is likely to SURVIVE.")
        else:
            st.error("❌ Prediction: Passenger is likely NOT to SURVIVE.")

    except Exception as e:
        st.error(f"Prediction error: {e}")

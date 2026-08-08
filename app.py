import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict whether the passenger survived.")

MODEL_FILE = "model.pkl"
PREPROCESSOR_FILE = "preprocessor.pkl"

if not os.path.exists(MODEL_FILE):
    st.error("model.pkl is missing. Please upload model.pkl to the same GitHub repository as app.py.")
    st.stop()

if not os.path.exists(PREPROCESSOR_FILE):
    st.error("preprocessor.pkl is missing. Please upload preprocessor.pkl to the same GitHub repository as app.py.")
    st.stop()

try:
    model = joblib.load(MODEL_FILE)
    preprocessor = joblib.load(PREPROCESSOR_FILE)
except Exception as e:
    st.error(f"Could not load the model files: {e}")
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
        prediction = int(model.predict(input_processed)[0])

        if prediction == 1:
            st.success("Prediction: Passenger is likely to SURVIVE.")
        else:
            st.error("Prediction: Passenger is likely NOT to SURVIVE.")
    except Exception as e:
        st.error(f"Prediction error: {e}")

# Titanic Survival Prediction

## Project Files
- app.py - Streamlit application
- train.py - Model training script
- requirements.txt - Required Python libraries
- titanic.csv - Titanic dataset
- model.pkl - Trained Random Forest model
- preprocessor.pkl - Saved preprocessing object
- README.md - Project information

## How to Run

1. Open Anaconda Prompt or VS Code terminal.
2. Go to this project folder.
3. Install requirements:

    pip install -r requirements.txt

4. If you want to retrain the model:

    python train.py

5. Start the Streamlit app:

    streamlit run app.py

## Model
Algorithm: Random Forest Classifier

Test accuracy at creation: 81.56%

## Prediction Inputs
- Passenger Class
- Sex
- Age
- Number of siblings/spouses
- Number of parents/children
- Fare
- Embarkation port

The app predicts whether the passenger is likely to survive.

# Titanic Survival Prediction

## Files
- app.py
- train.py
- requirements.txt
- titanic.csv
- model.pkl
- preprocessor.pkl
- README.md

## Model
Random Forest Classifier

## Dataset
Titanic passenger dataset with 891 rows and 12 columns.

## Test Accuracy
82.12%

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud
Upload ALL of these files to the SAME GitHub repository:
`app.py`, `requirements.txt`, `titanic.csv`, `model.pkl`, `preprocessor.pkl`.

The app loads `model.pkl` and `preprocessor.pkl` directly. `train.py` is included if you want to retrain the model, but it does not need to run when the already-trained pickle files are uploaded.

# Dataset Instructions

This directory holds the target dataset from the paper:

- **Dataset:** Kaggle Diabetes Prediction Dataset
- **Source:** https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset
- **Filename:** `diabetes_prediction_dataset.csv`
- **Dimensions:** 100,000 rows × 9 columns (`gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`, `diabetes`)
- **Class Distribution:** 91,500 negative (`0`, 91.5%) and 8,500 positive (`1`, 8.5%)

To verify the dataset locally:
```bash
python -c "from src.preprocessing import load_dataset, preliminary_summary; print(preliminary_summary(load_dataset()))"
```

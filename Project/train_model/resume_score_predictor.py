import os
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import warnings

warnings.filterwarnings("ignore")

DATASET_PATH = "data/resume_score_training_dataset.csv"
CLEANED_DATASET_PATH = "output/cleaned_resume_data.csv"
MODEL_PATH = "model/resume_score_model.pkl"

FEATURE_COLUMNS = [
    "total_experience_years",
    "skills_count",
    "certification_count",
    "project_count",
    "has_research_work"
]
TARGET_COLUMN = "resume_quality_score"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    os.makedirs("output", exist_ok=True)
    cleaned_df = df.copy()
    numeric_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    for col in numeric_columns:
        if col in cleaned_df.columns:
            cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors="coerce")
            cleaned_df[col].fillna(cleaned_df[col].median(), inplace=True)

    if "has_research_work" in cleaned_df.columns:
        cleaned_df["has_research_work"] = pd.to_numeric(
            cleaned_df["has_research_work"], errors="coerce"
        )
        cleaned_df["has_research_work"].fillna(0, inplace=True)
        cleaned_df["has_research_work"] = cleaned_df["has_research_work"].astype(int)

    if "candidate_id" in cleaned_df.columns:
        cleaned_df = cleaned_df.drop_duplicates(subset=["candidate_id"], keep="first")

    for col in numeric_columns:
        if col in cleaned_df.columns:
            cleaned_df[col] = cleaned_df[col].astype(float)

    cleaned_df = cleaned_df.reset_index(drop=True)
    cleaned_df.to_csv(CLEANED_DATASET_PATH, index=False)
    print(f"Cleaned data saved to {CLEANED_DATASET_PATH}")
    return cleaned_df


def train_model():
    os.makedirs("model", exist_ok=True)

    if os.path.exists(CLEANED_DATASET_PATH):
        df_cleaned = pd.read_csv(CLEANED_DATASET_PATH)
        print(f"Loaded cleaned dataset from {CLEANED_DATASET_PATH}")
    else:
        if not os.path.exists(DATASET_PATH):
            print(f"Error: Training dataset not found at {DATASET_PATH}")
            return
        df = pd.read_csv(DATASET_PATH)
        df_cleaned = clean_data(df)

    missing_columns = [
        col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df_cleaned.columns
    ]
    if missing_columns:
        print(f"Error: Missing required columns: {missing_columns}")
        return

    X = df_cleaned[FEATURE_COLUMNS]
    y = df_cleaned[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("regressor", RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            ))
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Mean Squared Error: {mse:.4f}")
    print(f"R² Score: {r2:.4f}")

    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


def score_predict(input_dict: dict) -> float:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Trained model not found. Run train_model first.")

    model = joblib.load(MODEL_PATH)
    feature_values = {}
    for feature in FEATURE_COLUMNS:
        value = input_dict.get(feature)
        if value is None or pd.isna(value):
            if feature == "total_experience_years":
                value = 0.0
            elif feature == "skills_count":
                value = 1.0
            else:
                value = 0.0
        try:
            value = float(value)
            if value < 0:
                value = 0.0
        except (ValueError, TypeError):
            value = 0.0
        feature_values[feature] = value

    input_df = pd.DataFrame([feature_values])
    predicted_score = model.predict(input_df)[0]
    predicted_score = max(0.0, min(100.0, float(predicted_score)))
    return predicted_score

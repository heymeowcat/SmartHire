import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

DATASET_PATH = "data/experience_level_training_dataset_backup.csv"
CLEANED_DATASET_PATH = "output/cleaned_experience_level_training_dataset.csv"
MODEL_PATH = "model/experience_level_model.pkl"

def clean_data(df):
    feature_columns = ['total_experience_years', 'skills_list', 'experience_level']
    df_cleaned_features = df.dropna(subset=feature_columns)
    df_cleaned_features.to_csv(CLEANED_DATASET_PATH, index=False)
    return df_cleaned_features

def train_model():
    df = pd.read_csv(DATASET_PATH)
    df = clean_data(df)

    X = df[['total_experience_years', 'skills_list']]
    Y = df['experience_level']

    categorical_features = ['skills_list']

    preprocessor = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)],
        remainder='passthrough'
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                min_samples_leaf=2,
                max_features="sqrt"
            ))
        ],
        memory="pipeline_cache"
    )

    pipeline.fit(X, Y)

    joblib.dump(pipeline, MODEL_PATH)

    print("Experience_level Model training completed and saved")

def experience_level_predict(input_dict: dict):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Trained Experience_level model not found. Run train_model first")

    model = joblib.load(MODEL_PATH)
    input_df = pd.DataFrame([input_dict])
    prediction = model.predict(input_df)[0]
    return prediction

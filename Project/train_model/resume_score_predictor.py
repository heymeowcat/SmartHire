import pandas as pd
import numpy as numpy
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import joblib
import os
import json


DATA_PATH = "data/resume_score_training_dataset.csv"
OUTPUT_PATH = "output/cleaned_resume_date.csv"
MODEL_PATH = "model/resume_score_model.pkl"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:

    try:
        df = df.copy()

        numeric_cols = ['total_experience_years','skills_count','certification_count','project_count','has_research_work','resume_quality_score']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        
        os.makedirs('output', exist_ok=True)

        df.to_csv(OUTPUT_PATH, index=False)
        return df
    except Exception as e:
         print(f"Error cleaning data: {str(e)}")



def train_model() -> None:

    df = pd.read_csv(DATA_PATH)
    df = clean_data(df)

    feature_cols = ['total_experience_years','skills_count','certification_count','project_count','has_research_work']

    X = df[feature_cols]
    y = df['resume_quality_score']

    #split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    #train
    model = LinearRegression()
    model.fit(X_train, y_train)

    #save model
    os.makedirs('model', exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("Resume score model saved Successfully")
    

def score_predict(input_dict: dict) -> float:

    try:
        model = joblib.load(MODEL_PATH)

        features = [
            input_dict.get('total_experience_years', 0),
            len(input_dict.get('skills',[])),
            len(input_dict.get('certifications',[])),
            len(input_dict.get('projects',[])),
            input_dict.get('has_research_work', 0)
        ]
        features_array = np.array([features])

        score = model.predict(features_array)[0]

        return max(0, min(10, float(score)))
    
    except Exception as e:
        print(f"Error predicting resume score: {str(e)}")
        return 5.0

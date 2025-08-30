import pandas as pd
import numpy as np
import json
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    try:
        os.makedirs('output', exist_ok=True)
        cleaned_df = df.copy()
        numeric_columns = ['total_experience_years', 'skills_count', 'certification_count', 
                          'project_count', 'resume_quality_score']
        
        for col in numeric_columns:
            if col in cleaned_df.columns:
                cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='coerce')
                cleaned_df[col].fillna(cleaned_df[col].median(), inplace=True)
        
        if 'has_research_work' in cleaned_df.columns:
            cleaned_df['has_research_work'] = pd.to_numeric(cleaned_df['has_research_work'], errors='coerce')
            cleaned_df['has_research_work'].fillna(0, inplace=True)
            cleaned_df['has_research_work'] = cleaned_df['has_research_work'].astype(int)
        
        if 'candidate_id' in cleaned_df.columns:
            cleaned_df = cleaned_df.drop_duplicates(subset=['candidate_id'], keep='first')
        
        for col in ['total_experience_years', 'skills_count', 'certification_count', 'project_count']:
            if col in cleaned_df.columns:
                Q1 = cleaned_df[col].quantile(0.25)
                Q3 = cleaned_df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                cleaned_df = cleaned_df[(cleaned_df[col] >= lower_bound) & (cleaned_df[col] <= upper_bound)]
        
        for col in numeric_columns:
            if col in cleaned_df.columns:
                cleaned_df[col] = cleaned_df[col].astype(float)
        
        cleaned_df = cleaned_df.reset_index(drop=True)
        
        output_path = 'output/cleaned_resume_data.csv'
        cleaned_df.to_csv(output_path, index=False)
        print(f"Cleaned data saved to {output_path}")
        print(f"Original dataset shape: {df.shape}")
        print(f"Cleaned dataset shape: {cleaned_df.shape}")
        
        return cleaned_df
        
    except Exception as e:
        print(f"Error in data cleaning: {str(e)}")
        return df

def train_model() -> None:
    try:
        os.makedirs('model', exist_ok=True)
        
        data_path = 'data/resume_score_training_dataset.csv'
        if not os.path.exists(data_path):
            print(f"Error: Training dataset not found at {data_path}")
            return
        
        df = pd.read_csv(data_path)
        print(f"Loaded training dataset with shape: {df.shape}")
        
        df_cleaned = clean_data(df)
        
        feature_columns = ['total_experience_years', 'skills_count', 'certification_count', 
                          'project_count', 'has_research_work']
        target_column = 'resume_quality_score'
        
        missing_columns = [col for col in feature_columns + [target_column] if col not in df_cleaned.columns]
        if missing_columns:
            print(f"Error: Missing required columns: {missing_columns}")
            return
        
        X = df_cleaned[feature_columns]
        y = df_cleaned[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Model Performance:")
        print(f"Mean Squared Error: {mse:.4f}")
        print(f"R² Score: {r2:.4f}")
        
        model_path = 'model/resume_score_model.pkl'
        scaler_path = 'model/feature_scaler.pkl'
        
        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)
        
        feature_info = {
            'feature_columns': feature_columns,
            'model_performance': {
                'mse': float(mse),
                'r2_score': float(r2)
            }
        }
        
        with open('model/model_info.json', 'w') as f:
            json.dump(feature_info, f, indent=2)
        
        print(f"Model saved to {model_path}")
        print(f"Scaler saved to {scaler_path}")
        print("Training completed successfully!")
        
    except Exception as e:
        print(f"Error in model training: {str(e)}")

def score_predict(input_dict: dict) -> float:
    try:
        required_features = ['total_experience_years', 'skills_count', 'certification_count', 
                           'project_count', 'has_research_work']
        
        model_path = 'model/resume_score_model.pkl'
        scaler_path = 'model/feature_scaler.pkl'
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained model not found at {model_path}. Please train the model first.")
        
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Feature scaler not found at {scaler_path}. Please train the model first.")
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        
        missing_features = [feature for feature in required_features if feature not in input_dict]
        if missing_features:
            raise ValueError(f"Missing required features in input: {missing_features}")
        
        feature_values = []
        for feature in required_features:
            value = input_dict.get(feature)
        
            if value is None or pd.isna(value):
                if feature == 'total_experience_years':
                    value = 0.0
                elif feature == 'skills_count':
                    value = 1.0 
                elif feature == 'certification_count':
                    value = 0.0
                elif feature == 'project_count':
                    value = 0.0
                elif feature == 'has_research_work':
                    value = 0.0
            
            try:
                value = float(value)
                if value < 0:
                    value = 0.0 
            except (ValueError, TypeError):
                print(f"Warning: Invalid value for {feature}: {input_dict.get(feature)}. Using default value.")
                value = 0.0
            
            feature_values.append(value)
        
        feature_array = np.array(feature_values).reshape(1, -1)
        
        feature_array_scaled = scaler.transform(feature_array)
        
        predicted_score = model.predict(feature_array_scaled)[0]
        
        predicted_score = max(0.0, min(100.0, float(predicted_score)))
        
        return predicted_score
        
    except FileNotFoundError as e:
        print(f"Model file error: {str(e)}")
        return 0.0
    except ValueError as e:
        print(f"Input validation error: {str(e)}")
        return 0.0
    except Exception as e:
        print(f"Error in score prediction: {str(e)}")
        return 0.0

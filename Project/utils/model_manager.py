import streamlit as st
import os
from train_model.resume_score_predictor import train_model as train_resume_model
from train_model.experience_level_estimator import train_model as train_exp_model

@st.cache_data
def initialize_models():
    models_initiated = True

    if not os.path.exists('model/resume_score_model.pkl'):
        st.info("Training resume score model... This may take a moment!")
        try:
            train_resume_model()
            st.success("Resume score model trained successfully!")
        except Exception as e:
            st.error(f"Error training resume score model: {str(e)}")
            models_initiated = False

    if not os.path.exists('model/experience_level_model.pkl'):
        st.info("Training experience level model... This may take a moment!")
        try:
            train_exp_model()
            st.success("Experience level model trained successfully!")
        except Exception as e:
            st.error(f"Error training experience level model: {str(e)}")
            models_initiated = False

    return models_initiated
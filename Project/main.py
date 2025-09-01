import streamlit as st
from utils.data_loader import initialize_data
from utils.model_manager import initialize_models
from tabs.resume_analysis import render_resume_analysis_tab
from tabs.qa_session import render_qa_session_tab
from tabs.scoreboard import render_scoreboard_tab

st.set_page_config(
    page_title="SmartHire: AI Interview Evaluation",
    layout="wide"
)

models_ready = initialize_models()
if not models_ready:
    st.error("Models failed to initialize")
    st.stop()

resume_files, job_descriptions = initialize_data()

if 'resume_features' not in st.session_state:
    st.session_state.resume_features = None
if 'interview_questions' not in st.session_state:
    st.session_state.interview_questions = None
if 'answers' not in st.session_state:
    st.session_state.answers = {}
if 'evaluations' not in st.session_state:
    st.session_state.evaluations = {}
if 'current_question_index' not in st.session_state:
    st.session_state.current_question_index = 0
if 'analysis_triggered' not in st.session_state:
    st.session_state.analysis_triggered = False

st.title("SmartHire: Generative AI for Streamlined Job Fit and Interview Evaluation")

tab1, tab2, tab3 = st.tabs(["Resume & Fit", "Interview QA Session", "Scoreboard"])

with tab1:
    render_resume_analysis_tab(resume_files, job_descriptions)

with tab2:
    render_qa_session_tab()

with tab3:
    render_scoreboard_tab()
import streamlit as st
import pandas as pd
import os

from utils.pdf_extractor import extract_text_from_pdf
from genAI.parser import extract_resume_features
from train_model.resume_score_predictor import score_predict, train_model as train_resume_model

st.set_page_config(
    page_title="SmartHire: AI Interview Evaluation",
    layout="wide"
)

def get_resume_files():
    resume_files = []
    try:
        base_path = 'data/resume'
        if not os.path.exists(base_path):
            st.error("Resume directory not found!")
            return resume_files

        for designation in os.listdir(base_path):
            designation_path = os.path.join(base_path, designation)
            if os.path.isdir(designation_path):
                for file in os.listdir(designation_path):
                    if file.endswith('.pdf'):
                        resume_files.append({
                            'designation': designation.replace('_',' ').title(),
                            'filename':file,
                            'display_name': file.replace('.pdf','').replace('_', ' '),
                            'path': os.path.join(designation_path, file)
                        })
    except Exception as e:
        st.error(f"Error loading resume files: {str(e)}")

    return resume_files    


def load_job_descriptions():
    try:
        df = pd.read_csv('data/job_descriptions.csv')
        return df
    except FileNotFoundError:
        st.warning("Job descriptions File not Found!")


# Initialize models
@st.cache_data
def Initialize_models():
    models_initiated = True

    #resume score model
    if not os.path.exists('model/resume_score_model.pkl'):
        st.info("Training resume score mode... This may take a moment!")
        try:
            train_resume_model()
            st.success("Resume score model trained successfully!")
        except Exception as e:
            st.error(f"Error training resume score model: {str(e)}")
            models_initiated = False

    #experience level model testing goes here


    return models_initiated

models_ready = Initialize_models()

if not models_ready:
    st.error("Models failed to initialize")
    st.stop()




# Load resume files, job descriptions
resume_files = get_resume_files()
job_descriptions = load_job_descriptions()


if 'resume_features' not in st.session_state:
    st.session_state.resume_features = None



# Main App goes here
st.title("SmartHire: Generative AI for Streamlined Job Fit and Interview Evaluation")

# Tabs
tab1, tab2, tab3 = st.tabs(["Resume & Fit", "Interview QA Session", "Scoreboard"])

# Tab 1
with tab1:
    st.header("Upload & Analyze Resume")

    col1, col2, col3 = st.columns(3)

    with col1:
        if resume_files:
            designations = list(set([r['designation'] for r in resume_files]))
            selected_designation = st.selectbox(
                "Select Designation",
                designations
            )

            # filter resumes by designation
            filtered_resumes = [r for r in resume_files if r['designation'] == selected_designation]
            resume_options = [r['display_name'] for r in filtered_resumes]
        
        else:
            st.error("No resume files found in 'data/resume' directory ")
            selected_designation = None
            filtered_resumes =[]
            resume_options =[]

    with col2:
        if filtered_resumes:
            selected_resume_idx = st.selectbox(
                "Select Resume",
                range(len(resume_options)),
                format_func=lambda x: resume_options[x]
            )
            selected_resume= filtered_resumes[selected_resume_idx]
        else:
            selected_resume = None

    with col3:
        job_titles = job_descriptions['job_title'].tolist()
        selected_job_title = st.selectbox(
            "Select Job Role",
            job_titles
        )
        selected_job = job_descriptions[job_descriptions['job_title'] == selected_job_title].iloc[0]

    #testing parser
    if selected_resume:
        analyze_col1, analyze_col2 = st.columns([2,3])

        with analyze_col1:
            if st.button("Analyze Resume", type="primary", use_container_width=True):
                with st.spinner("Analyzing resume... Please wait."):
                    try:
                        resume_text = extract_text_from_pdf(selected_resume['path'])

                        if resume_text:
                            st.session_state.resume_features = extract_resume_features(resume_text)
                            st.success("Resume text extracted successfully!")
                            st.rerun()
                        else:
                            st.error("Could not extract text from PDF. Please check the file.")
                    except Exception as e:
                        st.error("Error analyzing resume: {str(e)}")
                with analyze_col2:
                    st.markdown("""
                    <div class="info-card">
                    <strong>Analysis includes:</strong><br>
                    - Personal Information extraction<br>
                    - Skills and experience assessment<br>
                    - Job fit evaluation<br>
                    - Interview readiness scoring
                    </div>
                    """, unsafe_allow_html=True)

    # results
    if st.session_state.resume_features:
        st.markdown("---")
        st.subheader("Analysus Result")

        features = st.session_state.resume_features

        st.write(features)

        # testing resume score prediction

        features_for_model ={
            'total_experience_years': features.get('total_experience_years',0),
            'skills_count' : len(features.get('skills',[])),
            'certification_count': len(features.get('certifications',[])),
            'project_count': len(features.get('projects',[])),
            'has_research_work':features.get('has_research_work',0)
        }

        st.write(features_for_model)

        
        resume_score = score_predict(features_for_model)
        st.markdown(f"""
        <h4>Resume Quality Score<h4>
        <h2>{resume_score:.1f}/10</h2>
        """, unsafe_allow_html=True)




# Tab 2
with tab2:
    st.header("Interview QA Session")

# Tab 3
with tab3:
    st.header("Scoreboard Summary")

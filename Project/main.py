import streamlit as st
import pandas as pd
import os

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


# Load resume files, job descriptions
resume_files = get_resume_files()
job_descriptions = load_job_descriptions()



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





# Tab 2
with tab2:
    st.header("Interview QA Session")

# Tab 3
with tab3:
    st.header("Scoreboard Summary")

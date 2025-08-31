import streamlit as st
import pandas as pd
import os
from datetime import datetime
import json

from utils.pdf_extractor import extract_text_from_pdf
from genAI.parser import extract_resume_features
from train_model.resume_score_predictor import score_predict, train_model as train_resume_model
from train_model.experience_level_estimator import experience_level_predict, train_model as train_exp_model
from genAI.qa_generator import generate_interview_questions
from genAI.answer_evaluator import evaluate_interview_answer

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
        st.info("Training resume score model... This may take a moment!")
        try:
            train_resume_model()
            st.success("Resume score model trained successfully!")
        except Exception as e:
            st.error(f"Error training resume score model: {str(e)}")
            models_initiated = False

    #experience level model
    if not os.path.exists('model/experience_level_model.pkl'):
        st.info("Training experience level model... This may take a moment!")
        try:
            train_exp_model()
            st.success("Experience level model trained successfully!")
        except Exception as e:
            st.error(f"Error training experience level model: {str(e)}")
            models_initiated = False

    return models_initiated

models_ready = Initialize_models()

if not models_ready:
    st.error("Models failed to initialize")
    st.stop()




# Load resume files, job descriptions
resume_files = get_resume_files()
job_descriptions = load_job_descriptions()



def save_scoreboard_data(data):
    os.makedirs('output', exist_ok=True)
    
    df = pd.DataFrame([data])
    scoreboard_file = 'output/scoreboard.csv'
    
    if os.path.exists(scoreboard_file):
        existing_df = pd.read_csv(scoreboard_file)
        df = pd.concat([existing_df, df], ignore_index=True)
    
    df.to_csv(scoreboard_file, index=False)
    
    # Also save job-specific scoreboard
    job_specific_file = f'output/{data["job_title"].replace(" ", "_").lower()}_scoreboard.csv'
    job_df = df[df['job_title'] == data['job_title']]
    job_df.to_csv(job_specific_file, index=False)


def load_scoreboard_data():
    try:
        return pd.read_csv('output/scoreboard.csv')
    except FileNotFoundError:
        return pd.DataFrame()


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
                [''] + designations,
                key="designation_select"
            )
        else:
            st.error("No resume files found in 'data/resume' directory ")
            selected_designation = None

    with col2:
        if selected_designation and selected_designation !='':
            filtered_resumes = [r for r in resume_files if r['designation'] ==selected_designation]
            resume_options = [r['display_name'] for r in filtered_resumes]

            selected_resume_idx = st.selectbox(
                "Select Resume",
                range(-1, len(resume_options)),
                format_func=lambda x: '' if x ==-1 else resume_options[x],
                key="resume_select"
            )
            selected_resume = filtered_resumes[selected_resume_idx] if selected_resume_idx >= 0 else None
        else:
            selected_resume = None
            st.selectbox("Select Resume", [''], disabled=True)

    with col3:
        job_titles = job_descriptions['job_title'].tolist()
        selected_job_title = st.selectbox(
            "Select Job Role",
            ['']+job_titles,
            key="job_select"
        )
        selected_job = job_descriptions[job_descriptions['job_title'] == selected_job_title].iloc[0] if selected_job_title != '' else None


    if selected_designation and selected_designation != '' and selected_resume and selected_job_title and selected_job_title !='':
        if not st.session_state.analysis_triggered:
            st.session_state.analysis_triggered = True

            with st.spinner("Analyzing resume..."):
                try:
                    resume_text = extract_text_from_pdf(selected_resume['path'])

                    if resume_text:
                        st.session_state.resume_features = extract_resume_features(resume_text)
                        st.success("Resume text extracted successfully!")
                        st.rerun()
                    else:
                        st.error("Could not extract text from PDF. Please check the file.")
                        st.session_state.analysis_triggered = False
                except Exception as e:
                    st.error("Error analyzing resume: {str(e)}")
    else:
        if selected_designation == '' or selected_job_title == '' or not selected_resume:
            st.warning("Please select all three fields to proceed.")
        st.session_state.analysis_triggered = False

    


    if st.session_state.resume_features:
        with st.expander("Extracted Resume Features"):
            features = st.session_state.resume_features

            features_for_resume_model ={
            'total_experience_years': features.get('total_experience_years',0),
            'skills_count' : len(features.get('skills',[])),
            'certification_count': len(features.get('certifications',[])),
            'project_count': len(features.get('projects',[])),
            'has_research_work':features.get('has_research_work',0)
            }

            features_for_experience_level_model ={
            'total_experience_years': features.get('total_experience_years',0),
            'skills_list' : ",".join(features.get('skills',[])),
            'project_count': len(features.get('projects',[])),
            'leadership_experience':1.0 if features.get('leadership_experience') not in [None, 0] else 0.0
            }

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Personal Information")
                st.write(f"**Full Name:** {features.get('full_name', 'N/A')}")
                st.write(f"**Email:** {features.get('email', 'N/A')}")
                st.write(f"**Phone:** {features.get('phone', 'N/A')}")
                
                education = features.get('education',{})
                if education and any(education.values()):
                    st.write("**Education:**")
                    if education.get('degree'):
                        st.write(f"**Degree:** {education.get('degree', 'N/A')}")
                    if education.get('major'):
                        st.write(f"**Major:** {education.get('major', 'N/A')}")
                    if education.get('university'):
                        st.write(f"**University:** {education.get('university', 'N/A')}")
                    if education.get('start_date'):
                        st.write(f"**Start Date:** {education.get('start_date', 'N/A')}")
                    if education.get('end_date'):
                        st.write(f"**End Date:** {education.get('end_date', 'N/A')}")
                    if education.get('grade'):
                        st.write(f"**Grade:** {education.get('grade', 'N/A')}")
                else:
                    st.write("**Education:** N/A")
                    

                st.write(f"**Experience:** {features.get('total_experience_years', 0)}")
                st.write(f"**Education Level:** {features.get('education_level', 'N/A')}")
                st.write(f"**Leadership Experience:** {features.get('leadership_experience', 'N/A')}")
                st.write(f"**Has Research Work:** {features.get('has_research_work', 'N/A')}")

                if features.get('skills'):
                    st.subheader("Skills")
                    skills_text =", ".join(features['skills'])
                    st.write(skills_text)
            
            with col2:
                if features.get('projects'):
                    st.subheader("Projects")
                    for i, project in enumerate(features['projects'],1):
                        st.write(f"{i}  {project}")
                if features.get('certifications'):
                    st.subheader("Certifications")
                    for cert in features['certifications']:
                        st.write(f"● {cert}")

        st.markdown("### AI Evaluation Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            try:
                predicted_experience = experience_level_predict(features_for_experience_level_model)
                st.markdown("###### Experience Level")
                st.markdown(f"## {predicted_experience}")
            except Exception as e:
                st.error(f"Error in experience prediction: {str(e)}")
        with col2:
            try:
                resume_score = score_predict(features_for_resume_model)
                st.markdown("###### Resume Score")
                st.markdown(f"## {resume_score:.2f}")
            except Exception as e:
                st.error(f"Error in resume scoring: {str(e)}")
        with col3:
            try:
                job_fit_result = {
                    'job_fit':'Fit',
                    'reason': 'Candidate has relevant experience and skills'
                }
                st.markdown("###### Job Fit")
                st.markdown(f"## {job_fit_result.get('job_fit')}")

                st.session_state.predictions = {
                    'experience_level': predicted_experience,
                    'resume_score': resume_score,
                    'job_fit': job_fit_result,
                    'job_title': selected_job['job_title'],
                    'job_description': selected_job['job_summary']
                }

            except Exception as e:
                st.error(f"Error in job fit prediction: {str(e)}")
        
        if 'predictions' in st.session_state:
            st.markdown(f"**Reason for Fit:** {st.session_state.predictions['job_fit']['reason']}")

        st.success("Interview QA session initiated")


# TAB 2
with tab2:
    st.header("Interview QA Session")
    
    if not st.session_state.resume_features:
        st.warning("Resume Analysis Required")
        st.write("Please analyze a resume in the 'Resume Analysis & Job Fit' tab before starting the interview session.")
    else:
        if st.session_state.interview_questions is None:
            st.subheader("Generate Personalized Interview Questions")
            
            if st.button("Generate Interview Questions", type="primary"):
                with st.spinner("AI is generating personalized questions based on the resume and job requirements..."):
                    try:
                        st.session_state.interview_questions = generate_interview_questions(
                            st.session_state.resume_features,
                            st.session_state.predictions['job_description'],
                            st.session_state.predictions['job_fit']['reason'],
                            st.session_state.predictions['experience_level'],
                            st.session_state.predictions['resume_score'],
                            st.session_state.resume_features['full_name'],
                            st.session_state.predictions['job_title']
                        )
                        st.success("Questions generated successfully!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error generating questions: {str(e)}")
        
        if st.session_state.interview_questions:
            st.subheader(f"Interview Questions for {st.session_state.resume_features.get('full_name', 'Candidate')}")
            
            completed_count = len(st.session_state.evaluations)
            progress = completed_count / 5
            st.progress(progress, text=f"Progress: {completed_count}/5 questions completed")
            
            question_tabs = st.tabs([f"Q{i+1}" for i in range(5)])
            
            for i, (question_tab, question) in enumerate(zip(question_tabs, st.session_state.interview_questions)):
                with question_tab:
                    st.markdown(f"**Question {i+1}: {question['type'].title()} Question**")
                    st.write(question['question'])
                    
                    answer_key = f"answer_{question['id']}"
                    
                    if question['type'] == 'code':
                        answer = st.text_area(
                            "Your Code Solution:",
                            height=200,
                            key=answer_key,
                        )
                    else:
                        answer = st.text_area(
                            "Your Answer:",
                            height=150,
                            key=answer_key,
                        )
                
                    if answer.strip():
                        st.session_state.answers[question['id']] = answer
                    
                    eval_col1, eval_col2 = st.columns([1, 3])
                    
                    with eval_col1:
             
                        if answer.strip() and st.button(f"Evaluate Answer", key=f"eval_{question['id']}"):
                            with st.spinner("AI is evaluating your answer..."):
                                try:
                                    evaluation = evaluate_interview_answer(
                                        question['id'],
                                        question['type'],
                                        question['question'],
                                        question['reference_answer'],
                                        answer
                                    )
                                    st.session_state.evaluations[question['id']] = evaluation
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Evaluation error: {str(e)}")
                    
                    with eval_col2:
                        if question['id'] in st.session_state.evaluations:
                            eval_result = st.session_state.evaluations[question['id']]
                            
                            st.success(f"**Score: {eval_result['score']}/10**")
                            st.write(f"**Detailed Feedback:**")
                            st.write(eval_result['feedback'])
            
            st.markdown("---")
            all_answered = len(st.session_state.answers) == 5
            all_evaluated = len(st.session_state.evaluations) == 5
            
            col1, col2 = st.columns(2)
            
            with col1:
                if not all_answered:
                    st.warning(f"Please answer all questions ({len(st.session_state.answers)}/5 completed)")
                elif not all_evaluated:
                    st.warning(f"Please evaluate all answers ({len(st.session_state.evaluations)}/5 evaluated)")
            
            with col2:
                if all_evaluated:
                    if st.button("Submit to Scoreboard", type="primary"):
                        total_score = sum([eval_result['score'] for eval_result in st.session_state.evaluations.values()])
                        avg_score = total_score / 5
                        
                        scoreboard_data = {
                            'candidate_name': st.session_state.resume_features['full_name'],
                            'job_title': st.session_state.predictions['job_title'],
                            'experience_level': st.session_state.predictions['experience_level'],
                            'resume_score': st.session_state.predictions['resume_score'],
                            'job_fit': st.session_state.predictions['job_fit']['job_fit'],
                            'job_fit_reason': st.session_state.predictions['job_fit']['reason'],
                            'avg_qa_score': round(avg_score, 2),
                            'individual_scores': json.dumps({qid: eval_result['score'] for qid, eval_result in st.session_state.evaluations.items()}),
                            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        }
                        
                        try:
                            save_scoreboard_data(scoreboard_data)
                            st.success("Results submitted to scoreboard successfully!")
                            
                        except Exception as e:
                            st.error(f"Error submitting to scoreboard: {str(e)}")


# Tab 3
with tab3:
    st.header("Scoreboard Summary")

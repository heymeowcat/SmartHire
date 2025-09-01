import streamlit as st
import pandas as pd
import os
from datetime import datetime
import json
import plotly.graph_objects as go

from utils.pdf_extractor import extract_text_from_pdf
from genAI.parser import extract_resume_features
from train_model.resume_score_predictor import score_predict, train_model as train_resume_model
from train_model.experience_level_estimator import experience_level_predict, train_model as train_exp_model
from genAI.qa_generator import generate_interview_questions
from genAI.answer_evaluator import evaluate_interview_answer
from genAI.job_fit_predictor import job_fit_genai_predict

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


def get_scoreboard_files():
    scoreboard_files = []
    try:
        scoreboard_dir = 'output/scoreboard'
        if not os.path.exists(scoreboard_dir):
            st.warning("Scoreboard directory not found!")
            return scoreboard_files
            
        for filename in os.listdir(scoreboard_dir):
            if filename.endswith('_scoreboard.csv'):
                filepath = os.path.join(scoreboard_dir, filename)
                scoreboard_files.append({
                    'filename': filename,
                    'job_title': filename.replace('_scoreboard.csv', '').replace('_', ' '),
                    'path': filepath
                })
                
    except Exception as e:
        st.error(f"Error loading scoreboard files: {str(e)}")
        
    return scoreboard_files

def load_all_scoreboard_data():
    try:
        scoreboard_files = get_scoreboard_files()
        all_data = []
        
        
        for file_info in scoreboard_files:
            try:
                df = pd.read_csv(file_info['path'])
                all_data.append(df)
            except Exception as e:
                st.error(f"Error reading {file_info['filename']}: {str(e)}")
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            return combined_df
            
        return pd.DataFrame()
        
    except Exception as e:
        st.error(f"Error in load_all_scoreboard_data: {str(e)}")
        return pd.DataFrame()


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



def create_radar_chart(resume_features):
    
    skills_score = min(10, len(resume_features.get('skills', [])))
    cert_score = min(10, len(resume_features.get('certifications', [])) * 2)
    research_score = resume_features.get('has_research_work', 0) * 10
    project_score = min(10, len(resume_features.get('projects', [])) * 2)
    experience_score = min(10, resume_features.get('total_experience_years', 0))
    
    categories = ['Skills', 'Certifications', 'Research Work', 'Project Experience', 'Total Experience']
    values = [skills_score, cert_score, research_score, project_score, experience_score]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Interview Readiness',
        line_color='rgb(1,90,154)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 10]
            )),
        showlegend=True,
        title="Interview Readiness Radar Chart"
    )
    
    return fig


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
                job_fit_result = job_fit_genai_predict(
                    features,
                    selected_job['job_summary'],
                    selected_job['job_title']
                    )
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

        st.subheader("Interview Readiness")
           
        radar_fig = create_radar_chart(st.session_state.resume_features)
        st.plotly_chart(radar_fig, use_container_width=True)


        st.success("Interview QA session initiated")


# TAB 2
with tab2:
    st.header("Interview QA Session")
    
    def load_user_record(candidate_name, job_title):
        try:
            record_dir = 'output/records'
            filename = f"{candidate_name}_{job_title}.json".replace(" ","_")
            filepath = os.path.join(record_dir, filename)

            if os.path.exists(filepath):
                with open(filepath,'r') as f:
                    return json.load(f)
        except:
            return None    

    def save_user_record(candidate_name, job_title, session_data):
        try: 
            record_dir = 'output/records'
            os.makedirs(record_dir, exist_ok=True)

            filename = f"{candidate_name}_{job_title}.json".replace(" ","_")
            filepath = os.path.join(record_dir, filename)


            with open(filepath,'w') as f:
                json.dump(session_data, f, indent=2)

            return True
        except Exception as e:
            print(f"Error saving user record: {str(e)}")
            return False


    def load_all_records():
        try:
            record_dir = 'output/records'
            if not os.path.exists(record_dir): 
                return {}
                
            records = {}
            for filename in os.listdir(record_dir):
                if filename.endswith('.json'):
                    filepath = os.path.join(record_dir, filename)
                    with open(filepath, 'r') as f:
                        session_id = filename.replace('.json','')
                        records[session_id] = json.load(f)
            return records
        except:
            return {}


    def save_to_job_scoreboard(data):
        try:
            os.makedirs('output', exist_ok=True)
        
            df = pd.DataFrame([data])
            scoreboard_dir = 'output/scoreboard'
            os.makedirs(scoreboard_dir, exist_ok=True)
            
            job_title = scoreboard_data['job_title'].replace(" ","_")
            file_name = f"{job_title}_scoreboard.csv"
            filepath = os.path.join(scoreboard_dir,file_name)

            df = pd.DataFrame([scoreboard_data])

            if os.path.exists(filepath):
                existing_df = pd.read_csv(filepath)
                df = pd.concat([existing_df, df], ignore_index=True)

            df.to_csv(filepath, index = False)
            return True
        except Exception as e:
            print (f"Error saving scoreboard: {str(e)}")
            return False
    
    
    
    def get_session_id(candidate_name, job_title):
        return f"{candidate_name}_{job_title}".replace(" ", "_")
    
    all_records = load_all_records()
    
    if not st.session_state.resume_features:
        st.warning("Resume Analysis Required")
        st.write("Please analyze a resume in the 'Resume Analysis & Job Fit' tab before starting the interview session.")
    else:
        candidate_name = st.session_state.resume_features['full_name']
        job_title = st.session_state.predictions['job_title']
        session_id = get_session_id(candidate_name, job_title)

        existing_record = load_user_record(candidate_name,job_title)
        session_exists = existing_record is not None
        

        
        if session_exists:
            st.session_state.interview_questions = existing_record.get('questions',[])
            st.session_state.answers = existing_record.get('answers',[])
            st.session_state.evaluations = existing_record.get('evaluations',[])

            
        else:
            # generate new questions if not exists
            if st.session_state.interview_questions is None:
            
                with st.spinner("AI is generating personalized questions based on the resume and job requirements..."):
                    try:
                        st.session_state.interview_questions = generate_interview_questions(
                            st.session_state.resume_features,
                            st.session_state.predictions['job_description'],
                            st.session_state.predictions['job_fit']['reason'],
                            st.session_state.predictions['experience_level'],
                            st.session_state.predictions['resume_score'],
                            candidate_name,
                            job_title
                        )
                        
                        # Initialize new session
                        session_data = {
                            'candidate_name': candidate_name,
                            'job_title': job_title,
                            'questions': st.session_state.interview_questions,
                            'answers': {},
                            'evaluations': {},
                            'completed': False,
                            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        }

                        if save_user_record(candidate_name, job_title, session_data):
                            st.success("Questions generated successfully!")
                            st.rerun()
                        else:
                            st.error("Failed to save session record")
                       
                    except Exception as e:
                        st.error(f"Error generating questions: {str(e)}")

        all_records = load_all_records()
        
    
        for record_key, session_data in all_records.items():
            with st.expander(f"{session_data['candidate_name']} - {session_data['job_title']}", 
                           expanded=(record_key == session_id and not session_data.get('completed', False))):
                


                questions = session_data['questions']
                answers = session_data.get('answers', {})
                evaluations = session_data.get('evaluations', {})
                

                for i, question in enumerate(questions):
                    st.markdown(f"**Q{i+1}: {question['question']}**")
                    
                    answer_key = f"answer_{record_key}_{question['id']}"
                    
                    if question['type'] == 'code':
                        answer = st.text_area(
                            "Type your answer:",
                            value=answers.get(question['id'], ''),
                            height=200,
                            key=answer_key,
                            disabled=session_data.get('completed', False)
                        )
                    else:
                        answer = st.text_area(
                            "Type your answer:",
                            value=answers.get(question['id'], ''),
                            height=150,
                            key=answer_key,
                            disabled=session_data.get('completed', False)
                        )
                    
                    
                    
                    if not session_data.get('completed', False):
                            if st.button(f"Submit Answer", key=f"submit_{record_key}_{question['id']}"):
                                if answer.strip():
                                    with st.spinner("AI is evaluating your answer..."):
                                        try:
                                            evaluation = evaluate_interview_answer(
                                                question['id'],
                                                question['type'],
                                                question['question'],
                                                question['reference_answer'],
                                                answer
                                            )
                                            
                                            session_data['answers'][question['id']] = answer
                                            session_data['evaluations'][question['id']] = evaluation
                                            save_user_record(session_data['candidate_name'], session_data['job_title'],session_data)
                                            
                                            st.rerun()
                                        except Exception as e:
                                            st.error(f"Evaluation error: {str(e)}")
                                else:
                                    st.warning("Please provide an answer before submitting.")
                    
                    
                    if question['id'] in evaluations:
                        eval_result = evaluations[question['id']]

                        try:
                            if eval_result and isinstance(eval_result, dict):
                                score = eval_result.get('score',0)
                                feedback = eval_result.get('feedback','No feedback available')

                                st.write('**Score:**')
                                st.badge(f"{score}/10", color="green")
                                st.write(f"**Feedback:** {feedback}")
                            else:
                                st.warning("Evaluation result is invalid")
                        except Exception as e:
                            st.error(f"Error displaying evaluation: {str(e)}")

            
                all_questions_completed = len(evaluations) == 5
                
                if all_questions_completed and not session_data.get('completed', False):
                    if st.button(f"Complete QA Session", key=f"complete_{record_key}", type="primary"):
                     
                        total_score = sum([eval_result['score'] for eval_result in evaluations.values()])
                        avg_score = total_score / 5
                        
                        scoreboard_data = {
                            'candidate_name': session_data['candidate_name'],
                            'job_title': session_data['job_title'],
                            'experience_level': st.session_state.predictions['experience_level'] if record_key == session_id else 'N/A',
                            'resume_score': st.session_state.predictions['resume_score'] if record_key == session_id else 0,
                            'job_fit': st.session_state.predictions['job_fit']['job_fit'] if record_key == session_id else 'N/A',
                            'job_fit_reason': st.session_state.predictions['job_fit']['reason'] if record_key == session_id else 'N/A',
                            'avg_qa_score': round(avg_score, 2),
                            'individual_scores': json.dumps({qid: eval_result['score'] for qid, eval_result in evaluations.items()}),
                            'timestamp': session_data['timestamp']
                        }
                        
                        try:
                            save_to_job_scoreboard(scoreboard_data)
                            
                            session_data['completed'] = True
                            session_data['scoreboard_submitted'] = True
                            save_user_record(session_data['candidate_name'], session_data['job_title'],session_data)

                            
                            st.success("Scoreboard updated!")
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"Error submitting to scoreboard: {str(e)}")
                
                elif session_data.get('completed', False):
                    st.success("QA Session Completed - Results submitted to scoreboard")
                else:
                    unanswered_count = 5 - len(evaluations)
                    st.warning(f"Complete all questions to finish the session. {unanswered_count} question(s) remaining.")

# Tab 3
with tab3:
    st.header("Scoreboard Summary")

    scoreboard_df = load_all_scoreboard_data()

    if not scoreboard_df.empty:

        job_titles = list(scoreboard_df['job_title'].unique())
        selected_job_title = st.selectbox("Select a Job Role", job_titles)

        filtered_df = scoreboard_df[scoreboard_df['job_title']== selected_job_title].copy()
        # do accending descending later if needed here
        

        display_df = filtered_df[['candidate_name', 'job_title', 'experience_level', 'resume_score', 'avg_qa_score', 'job_fit_reason']]
        display_df['resume_score'] = display_df['resume_score'].round(2)
        display_df['avg_qa_score'] = display_df['avg_qa_score'].round(2)


        display_df.columns =['Candidate', 'Job Role', 'Experience Level', 'Resume Score', 'Average QA Score', 'Job Fit Reason']



        st.table(display_df)
        
        




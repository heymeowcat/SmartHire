import streamlit as st
import os
from utils.pdf_extractor import extract_text_from_pdf
from genAI.parser import extract_resume_features
from train_model.resume_score_predictor import score_predict
from train_model.experience_level_estimator import experience_level_predict
from genAI.job_fit_predictor import job_fit_genai_predict
from utils.radar_chart import create_radar_chart
from utils.session_manager import save_uploaded_resume

def render_resume_analysis_tab(resume_files, job_descriptions):
    st.header("Upload & Analyze Resume")

    if not resume_files:
        st.error("No resume files found in 'data/resume' directory ")
        return

    selected_designation, selected_resume, selected_job = _render_selection_interface(resume_files, job_descriptions)
    
    _handle_selection_changes(selected_designation, selected_resume, selected_job)
    
    if _should_trigger_analysis(selected_designation, selected_resume, selected_job):
        _perform_resume_analysis(selected_resume)
    elif _has_incomplete_selection(selected_designation, selected_resume, selected_job):
        st.warning("Please select all three fields to proceed.")
        _clear_analysis_results()

    if st.session_state.resume_features:
        _display_resume_features(st.session_state.resume_features, selected_job)

def _handle_selection_changes(selected_designation, selected_resume, selected_job):
    """Handle changes in selections and reset state accordingly."""
    current_selection = {
        'designation': selected_designation,
        'resume': selected_resume['filename'] if selected_resume else None,
        'job': selected_job['job_title'] if selected_job is not None else None
    }
    
    # Initialize previous selection if not exists
    if 'previous_selection' not in st.session_state:
        st.session_state.previous_selection = {'designation': None, 'resume': None, 'job': None}
    
    # Check if any selection changed
    if current_selection != st.session_state.previous_selection:
        _reset_analysis_state()
        st.session_state.previous_selection = current_selection.copy()

def _reset_analysis_state():
    """Reset all analysis-related session state."""
    st.session_state.analysis_triggered = False
    st.session_state.resume_features = None
    if 'predictions' in st.session_state:
        del st.session_state.predictions
    # Reset interview-related state when selections change
    st.session_state.interview_questions = None
    if 'answers' in st.session_state:
        st.session_state.answers = {}
    if 'evaluations' in st.session_state:
        st.session_state.evaluations = {}

def _clear_analysis_results():
    """Clear analysis results when selection is incomplete."""
    if not st.session_state.analysis_triggered:
        st.session_state.resume_features = None
        if 'predictions' in st.session_state:
            del st.session_state.predictions

def _render_selection_interface(resume_files, job_descriptions):
    """Render the three-column selection interface and return selected values."""
    col1, col2, col3 = st.columns(3)

    selected_designation = _render_designation_selector(col1, resume_files)
    selected_resume = _render_resume_selector(col2, resume_files, selected_designation)
    selected_job = _render_job_selector(col3, job_descriptions)
    
    return selected_designation, selected_resume, selected_job

def _render_designation_selector(col, resume_files):
    """Render designation selector in the given column."""
    with col:
        designations = list(set([r['designation'] for r in resume_files]))
        return st.selectbox(
            "Select Designation",
            [''] + designations,
            key="designation_select"
        )

def _render_resume_selector(col, resume_files, selected_designation):
    """Render resume selector in the given column."""
    with col:
        if not selected_designation or selected_designation == '':
            st.selectbox("Select Resume", [''], disabled=True)
            return None
        
        filtered_resumes = [r for r in resume_files if r['designation'] == selected_designation]
        resume_options = [r['filename'] for r in filtered_resumes]
        
        upload_option = "📂 Upload New Resume... "
        all_options = [upload_option] + resume_options

        selected_resume_idx = st.selectbox(
            "Select Resume",
            range(-1, len(all_options)),
            format_func=lambda x: '' if x == -1 else all_options[x],
            key="resume_select"
        )
        
        if selected_resume_idx == 0:
            _handle_resume_upload(selected_designation)
            return None
        elif selected_resume_idx > 0:
            return filtered_resumes[selected_resume_idx - 1]
        else:
            return None

def _handle_resume_upload(selected_designation):
    """Handle the resume upload process with popup modal."""
    with st.expander("Upload New Resume", expanded=True):
        st.markdown("### Upload Resume Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            designation_input = st.text_input(
                "Designation",
                value=selected_designation,
                placeholder="e.g., Software Engineer, Data Scientist",
                key="upload_designation"
            )
        
        with col2:
            candidate_name = st.text_input(
                "Candidate Name",
                key="upload_candidate_name"
            )
        
        uploaded_file = st.file_uploader(
            "Choose Resume PDF",
            type=['pdf'],
            key="resume_file_uploader"
        )
        
        col_upload, col_cancel = st.columns([1, 1])
        
        with col_upload:
            if st.button("Save Resume", type="primary", key="save_resume_btn"):
                if uploaded_file and designation_input and candidate_name:
                    success = save_uploaded_resume(uploaded_file, designation_input, candidate_name)
                    if success:
                        st.success("Resume uploaded successfully!")
                        st.balloons()
                        st.session_state.pop('upload_designation', None)
                        st.session_state.pop('upload_candidate_name', None)
                        st.session_state.pop('resume_file_uploader', None)
                        st.rerun()
                    else:
                        st.error("Failed to save resume. Please try again.")
                else:
                    st.warning("Please fill in all fields and select a PDF file.")
        
        with col_cancel:
            if st.button("Cancel", key="cancel_upload_btn"):
                st.session_state.pop('upload_designation', None)
                st.session_state.pop('upload_candidate_name', None)
                st.session_state.pop('resume_file_uploader', None)
                st.rerun()

def _render_job_selector(col, job_descriptions):
    """Render job selector in the given column."""
    with col:
        job_titles = job_descriptions['job_title'].tolist()
        selected_job_title = st.selectbox(
            "Select Job Role",
            [''] + job_titles,
            key="job_select"
        )
        
        if selected_job_title == '':
            return None
        
        return job_descriptions[job_descriptions['job_title'] == selected_job_title].iloc[0]

def _should_trigger_analysis(selected_designation, selected_resume, selected_job):
    """Check if analysis should be triggered."""
    return (selected_designation and selected_designation != '' and 
            selected_resume and selected_job is not None and 
            not st.session_state.analysis_triggered)

def _has_incomplete_selection(selected_designation, selected_resume, selected_job):
    """Check if selection is incomplete."""
    return (selected_designation == '' or not selected_resume or selected_job is None)

def _perform_resume_analysis(selected_resume):
    """Perform the resume analysis process."""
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
            st.error(f"Error analyzing resume: {str(e)}")
            st.session_state.analysis_triggered = False

def _is_extraction_failed(features):
    failed_indicators = [
        features.get('full_name') == 'None',
        features.get('email') == 'None', 
        features.get('phone') == 'None',
        features.get('total_experience_years', 0) == 0.0,
        features.get('education_level') == 'None',
        len(features.get('skills', [])) == 0,
        len(features.get('projects', [])) == 0,
        len(features.get('certifications', [])) == 0
    ]
    
   
    return sum(failed_indicators) >= 6 

def _display_resume_features(features, selected_job):
    with st.expander("Extracted Resume Features"):
        _render_feature_columns(features)
    
    _display_evaluation_results(features, selected_job)

def _render_feature_columns(features):
    """Render the two-column layout for resume features."""
    col1, col2 = st.columns(2)
    
    with col1:
        _render_personal_info(features)
        _render_skills_section(features)
    
    with col2:
        _render_projects_section(features)
        _render_certifications_section(features)

def _render_personal_info(features):
    """Render personal information section."""
    st.subheader("Personal Information")
    st.write(f"**Full Name:** {features.get('full_name', 'N/A')}")
    st.write(f"**Email:** {features.get('email', 'N/A')}")
    st.write(f"**Phone:** {features.get('phone', 'N/A')}")
    
    _render_education_info(features)
    
    st.write(f"**Experience:** {features.get('total_experience_years', 0)}")
    st.write(f"**Education Level:** {features.get('education_level', 'N/A')}")
    st.write(f"**Leadership Experience:** {features.get('leadership_experience', 'N/A')}")
    st.write(f"**Has Research Work:** {features.get('has_research_work', 'N/A')}")

def _render_education_info(features):
    """Render education information."""
    education = features.get('education', {})
    
    if not education or not any(education.values()):
        st.write("**Education:** N/A")
        return
    
    st.write("**Education:**")
    education_fields = [
        ('degree', 'Degree'),
        ('major', 'Major'),
        ('university', 'University'),
        ('start_date', 'Start Date'),
        ('end_date', 'End Date'),
        ('grade', 'Grade')
    ]
    
    for field, label in education_fields:
        if education.get(field):
            st.write(f"**{label}:** {education.get(field, 'N/A')}")

def _render_skills_section(features):
    """Render skills section."""
    if features.get('skills'):
        st.subheader("Skills")
        skills_text = ", ".join(features['skills'])
        st.write(skills_text)

def _render_projects_section(features):
    """Render projects section."""
    if features.get('projects'):
        st.subheader("Projects")
        for i, project in enumerate(features['projects'], 1):
            st.write(f"{i}  {project}")

def _render_certifications_section(features):
    """Render certifications section."""
    if features.get('certifications'):
        st.subheader("Certifications")
        for cert in features['certifications']:
            st.write(f"■ {cert}")

def _display_evaluation_results(features, selected_job):
    st.markdown("### AI Evaluation Results")

    extraction_failed = _is_extraction_failed(features)
    
    resume_model_features = _prepare_resume_model_features(features)
    experience_model_features = _prepare_experience_model_features(features)

    col1, col2, col3 = st.columns(3)
    
    experience_level = _display_experience_prediction(col1, experience_model_features, extraction_failed)
    resume_score = _display_resume_score(col2, resume_model_features, extraction_failed)
    _display_job_fit_prediction(col3, features, selected_job, experience_level, resume_score)
    
    _display_job_fit_reason()
    _display_interview_readiness(features)

def _prepare_resume_model_features(features):
    """Prepare features for resume scoring model."""
    return {
        'total_experience_years': features.get('total_experience_years', 0),
        'skills_count': len(features.get('skills', [])),
        'certification_count': len(features.get('certifications', [])),
        'project_count': len(features.get('projects', [])),
        'has_research_work': features.get('has_research_work', 0)
    }

def _prepare_experience_model_features(features):
    """Prepare features for experience level model."""
    leadership_exp = 1.0 if features.get('leadership_experience') not in [None, 0] else 0.0
    
    return {
        'total_experience_years': features.get('total_experience_years', 0),
        'skills_list': ",".join(features.get('skills', [])),
        'project_count': len(features.get('projects', [])),
        'leadership_experience': leadership_exp
    }

def _display_experience_prediction(col, features, extraction_failed):
    """Display experience level prediction."""
    with col:
        if extraction_failed:
            st.metric(
                label="Experience Level",
                value="Error"
            )
            st.error("Analysis not available - Resume feature extraction failed")
            return None
            
        try:
            predicted_experience = experience_level_predict(features)
            st.metric(
                label="Experience Level",
                value=predicted_experience
            )
            return predicted_experience
        except Exception as e:
            st.error(f"Error in experience prediction: {str(e)}")
            return None

def _display_resume_score(col, features, extraction_failed):
    """Display resume score prediction."""
    with col:
        if extraction_failed:
            st.metric(
                label="Resume Score",
                value="Error"
            )
            st.error("Analysis not available - Resume feature extraction failed")
            return None
            
        try:
            resume_score = score_predict(features)
            st.metric(
                label="Resume Score",
                value=f"{resume_score:.2f}"
            )
            return resume_score
        except Exception as e:
            st.error(f"Error in resume scoring: {str(e)}")
            return None

def _display_job_fit_prediction(col, features, selected_job, experience_level, resume_score):
    """Display job fit prediction and save predictions to session state."""
    with col:
        job_fit_result = job_fit_genai_predict(
            features,
            selected_job['job_summary'],
            selected_job['job_title']
        )
        
        job_fit_value = job_fit_result.get('job_fit', 'Error')
        
        if job_fit_value == 'Error':
            error_reason = job_fit_result.get('reason', 'Unknown error occurred')
            st.error(f"**Job fit prediction failed:** {error_reason}")
        else:
            st.metric(
                label="Job Fit",
                value=job_fit_value
            )
        
        st.session_state.predictions = {
            'experience_level': experience_level,
            'resume_score': resume_score,
            'job_fit': job_fit_result,
            'job_title': selected_job['job_title'],
            'job_description': selected_job['job_summary']
        }

def _display_job_fit_reason():
    """Display job fit reasoning if available."""
    if 'predictions' in st.session_state:
        job_fit_data = st.session_state.predictions['job_fit']
        job_fit_value = job_fit_data.get('job_fit', 'Error')
        reason = job_fit_data.get('reason', 'No reason provided')
        
        if job_fit_value == 'Error':
            st.error(f"**Error:** {reason}")
        else:
            st.markdown(f"**Reason for Fit:** {reason}")

def _display_interview_readiness(features):
    """Display interview readiness section."""
    st.subheader("Interview Readiness")
    
    radar_fig = create_radar_chart(features)
    st.plotly_chart(radar_fig, use_container_width=True)
    
    if 'predictions' in st.session_state:
        job_fit = st.session_state.predictions['job_fit'].get('job_fit', '')
        if job_fit == 'Fit':
            st.success("Interview QA session initiated")
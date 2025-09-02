import streamlit as st
import json
from datetime import datetime
from utils.session_manager import load_user_record, save_user_record, load_all_records, save_to_job_scoreboard, get_session_id
from genAI.qa_generator import generate_interview_questions
from genAI.answer_evaluator import evaluate_interview_answer

def render_qa_session_tab():
    st.header("Interview QA Session")
    
    if not st.session_state.resume_features:
        st.warning("Resume Analysis Required")
        st.write("Please analyze a resume in the 'Resume Analysis & Job Fit' tab before starting the interview session.")
        return

    if not _is_candidate_fit():
        return 
    
    candidate_name = st.session_state.resume_features['full_name']
    job_title = st.session_state.predictions['job_title']
    session_id = get_session_id(candidate_name, job_title)

    _initialize_session_state(candidate_name, job_title)
    all_records = load_all_records()
    _display_interview_sessions(all_records, session_id)

def _is_candidate_fit():
    if st.session_state.predictions['job_fit']['job_fit'] == 'Fit':
        return True
    elif st.session_state.predictions['job_fit']['job_fit'] == 'Error':
        st.warning("Error in Job Prediction")
    else:
        return False

def _initialize_session_state(candidate_name, job_title):
    """Initialize session state with existing or new interview data."""
    existing_record = load_user_record(candidate_name, job_title)
    
    if existing_record:
        st.session_state.interview_questions = existing_record.get('questions', [])
        st.session_state.answers = existing_record.get('answers', [])
        st.session_state.evaluations = existing_record.get('evaluations', [])
    elif st.session_state.interview_questions is None:
        _generate_new_questions(candidate_name, job_title)

def _generate_new_questions(candidate_name, job_title):
    with st.spinner("AI is generating personalized questions based on the resume and job requirements..."):
        try:
            questions = generate_interview_questions(
                st.session_state.resume_features,
                st.session_state.predictions['job_description'],
                st.session_state.predictions['job_fit']['reason'],
                st.session_state.predictions['experience_level'],
                st.session_state.predictions['resume_score'],
                candidate_name,
                job_title
            )
            
            # Check if questions were actually generated
            if not questions:
                st.error("Failed to generate questions. Please try again.")
                return
                
            st.session_state.interview_questions = questions
            session_data = _create_session_data(candidate_name, job_title)
            
            if save_user_record(candidate_name, job_title, session_data):
                st.success("Questions generated successfully!")
                st.rerun()
            else:
                st.error("Failed to save session record")
        except Exception as e:
            st.error(f"Error generating questions: {str(e)}")
            st.session_state.interview_questions = [] 

def _create_session_data(candidate_name, job_title):
    return {
        'candidate_name': candidate_name,
        'job_title': job_title,
        'questions': st.session_state.interview_questions,
        'answers': {},
        'evaluations': {},
        'completed': False,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

def _display_interview_sessions(all_records, current_session_id):
    for record_key, session_data in all_records.items():
        is_current_and_incomplete = (record_key == current_session_id and 
                                   not session_data.get('completed', False))
        
        with st.expander(f"{session_data['candidate_name']} - {session_data['job_title']}", 
                       expanded=is_current_and_incomplete):
            
            questions = session_data['questions']
            answers = session_data.get('answers', {})
            evaluations = session_data.get('evaluations', {})
            
            _display_questions_and_answers(record_key, session_data, questions, answers, evaluations)
            _handle_session_completion(record_key, session_data, evaluations, current_session_id)

def _display_questions_and_answers(record_key, session_data, questions, answers, evaluations):
    is_completed = session_data.get('completed', False)
    
    if not questions:
        st.error("No questions available for this session. Please try regenerating questions.")

    
    for i, question in enumerate(questions):
        if not question or 'question' not in question:
            st.error(f"Question {i+1} is malformed. Skipping...")
            continue
            
        st.markdown(f"**Q{i+1}: {question['question']}**")
        
        answer = _render_answer_input(record_key, question, answers, is_completed)
        
        if not is_completed:
            _handle_answer_submission(record_key, session_data, question, answer)
        
        if question.get('id') in evaluations:
            _display_evaluation_result(evaluations[question['id']])

def _render_answer_input(record_key, question, answers, is_completed):
    """Render the appropriate input widget for the question type."""
    answer_key = f"answer_{record_key}_{question['id']}"
    current_answer = answers.get(question['id'], '')
    height = 200 if question['type'] == 'code' else 150
    
    return st.text_area(
        "Type your answer:",
        value=current_answer,
        height=height,
        key=answer_key,
        disabled=is_completed
    )

def _handle_answer_submission(record_key, session_data, question, answer):
    if st.button("Submit Answer", key=f"submit_{record_key}_{question['id']}"):
        if not answer.strip():
            st.warning("Please provide an answer before submitting.")
            return
        
        with st.spinner("AI is evaluating your answer..."):
            try:
                evaluation = evaluate_interview_answer(
                    question['id'],
                    question['type'],
                    question['question'],
                    question['reference_answer'],
                    answer
                )
                
                _save_answer_and_evaluation(session_data, question['id'], answer, evaluation)
                st.rerun()
            except Exception as e:
                st.error(f"Evaluation error: {str(e)}")

def _save_answer_and_evaluation(session_data, question_id, answer, evaluation):
    session_data['answers'][question_id] = answer
    session_data['evaluations'][question_id] = evaluation
    save_user_record(session_data['candidate_name'], session_data['job_title'], session_data)

def _display_evaluation_result(eval_result):
    try:
        if not eval_result or not isinstance(eval_result, dict):
            st.warning("Evaluation result is invalid")
            return
        
        score = eval_result.get('score', 0)
        feedback = eval_result.get('feedback', 'No feedback available')

        st.write('**Score:**')
        st.badge(f"{score}/10", color="green")
        st.write(f"**Feedback:** {feedback}")
    except Exception as e:
        st.error(f"Error displaying evaluation: {str(e)}")

def _handle_session_completion(record_key, session_data, evaluations, current_session_id):
    all_questions_completed = len(evaluations) == 5
    is_completed = session_data.get('completed', False)
    
    if all_questions_completed and not is_completed:
        if st.button("Complete QA Session", key=f"complete_{record_key}", type="primary"):
            _complete_session(record_key, session_data, evaluations, current_session_id)
    elif is_completed:
        st.success("QA Session Completed - Results submitted to scoreboard")
    else:
        unanswered_count = 5 - len(evaluations)
        st.warning(f"Complete all questions to finish the session. {unanswered_count} question(s) remaining.")

def _complete_session(record_key, session_data, evaluations, current_session_id):
    """Complete the session and submit to scoreboard."""
    try:
        scoreboard_data = _create_scoreboard_data(session_data, evaluations, record_key, current_session_id)
        save_to_job_scoreboard(scoreboard_data)
        
        session_data['completed'] = True
        session_data['scoreboard_submitted'] = True
        save_user_record(session_data['candidate_name'], session_data['job_title'], session_data)
        
        st.success("Scoreboard updated!")
        st.rerun()
    except Exception as e:
        st.error(f"Error submitting to scoreboard: {str(e)}")

def _create_scoreboard_data(session_data, evaluations, record_key, current_session_id):
    """Create scoreboard data structure."""
    total_score = sum([eval_result['score'] for eval_result in evaluations.values()])
    avg_score = total_score / 5
    is_current_session = record_key == current_session_id
    
    return {
        'candidate_name': session_data['candidate_name'],
        'job_title': session_data['job_title'],
        'experience_level': st.session_state.predictions['experience_level'] if is_current_session else 'N/A',
        'resume_score': st.session_state.predictions['resume_score'] if is_current_session else 0,
        'job_fit': st.session_state.predictions['job_fit']['job_fit'] if is_current_session else 'N/A',
        'job_fit_reason': st.session_state.predictions['job_fit']['reason'] if is_current_session else 'N/A',
        'avg_qa_score': round(avg_score, 2),
        'individual_scores': json.dumps({qid: eval_result['score'] for qid, eval_result in evaluations.items()}),
        'timestamp': session_data['timestamp']
    }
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
            if st.session_state.interview_questions is None:
                _generate_new_questions(candidate_name, job_title)

        all_records = load_all_records()
        _display_interview_sessions(all_records, session_id)

def _generate_new_questions(candidate_name, job_title):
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

def _display_interview_sessions(all_records, current_session_id):
    for record_key, session_data in all_records.items():
        with st.expander(f"{session_data['candidate_name']} - {session_data['job_title']}", 
                       expanded=(record_key == current_session_id and not session_data.get('completed', False))):
            
            questions = session_data['questions']
            answers = session_data.get('answers', {})
            evaluations = session_data.get('evaluations', {})
            
            _display_questions_and_answers(record_key, session_data, questions, answers, evaluations)
            _handle_session_completion(record_key, session_data, evaluations, current_session_id)

def _display_questions_and_answers(record_key, session_data, questions, answers, evaluations):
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
            _display_evaluation_result(evaluations[question['id']])

def _display_evaluation_result(eval_result):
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

def _handle_session_completion(record_key, session_data, evaluations, current_session_id):
    all_questions_completed = len(evaluations) == 5
    
    if all_questions_completed and not session_data.get('completed', False):
        if st.button(f"Complete QA Session", key=f"complete_{record_key}", type="primary"):
         
            total_score = sum([eval_result['score'] for eval_result in evaluations.values()])
            avg_score = total_score / 5
            
            scoreboard_data = {
                'candidate_name': session_data['candidate_name'],
                'job_title': session_data['job_title'],
                'experience_level': st.session_state.predictions['experience_level'] if record_key == current_session_id else 'N/A',
                'resume_score': st.session_state.predictions['resume_score'] if record_key == current_session_id else 0,
                'job_fit': st.session_state.predictions['job_fit']['job_fit'] if record_key == current_session_id else 'N/A',
                'job_fit_reason': st.session_state.predictions['job_fit']['reason'] if record_key == current_session_id else 'N/A',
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
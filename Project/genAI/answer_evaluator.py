from genAI.prompts import get_prompt_code_evaluator, get_prompt_conceptual_feedback
from genAI.generator import code_evaluation, concept_evaluation
from sentence_transformers import SentenceTransformer, util

def evaluate_interview_answer(
    question_id:str,
    question_type: str,
    question_text:str,
    reference_answer:str,
    student_answer:str
):
    try:
        if question_type == 'code':
            evaluation_result = evaluate_coding_answer(
                question_text=question_text,
                reference_answer=reference_answer,
                student_answer=student_answer)
        elif question_type == 'concept':
            evaluation_result = evaluate_conceptual_answer(
                question_text=question_text,
                reference_answer=reference_answer,
                student_answer=student_answer)

        return {
            'question_id': question_id,
            'score':evaluation_result[0],
            'feedback': evaluation_result[1]
        }
    except Exception as e:
        print(f"Error in evaluate_interview_answer: {str(e)}")
        return {
            'score': 0.0,
            'feedback': f'Evaluation failed: {str(e)}'
        }

def evaluate_conceptual_answer(question_text: str, reference_answer: str, student_answer: str) -> tuple:
    
    score = similarity_search_score(reference_answer=reference_answer, student_answer=student_answer)

    prompt = get_prompt_conceptual_feedback(
                question_text=question_text,
                reference_answer=reference_answer,
                student_answer=student_answer)

    response = concept_evaluation(prompt=prompt)
    feedback = response.get('feedback', 'No feedback available')

    return (score, feedback)

def similarity_search_score(reference_answer:str, student_answer:str)->float:

    model = SentenceTransformer('all-MiniLM-L6-V2')

    student_embed = model.encode(student_answer, convert_to_tensor=True)
    reference_embed = model.encode(reference_answer, convert_to_tensor=True)
 
    similarity =  util.cos_sim(student_embed, reference_embed)

    score = round(((similarity.item() + 1)/2) * 10,2)

    return score


def evaluate_coding_answer(
    question_text:str,
    reference_answer:str,
    student_answer:str
    )->tuple :

    prompt = get_prompt_code_evaluator(
                question_text=question_text,
                reference_answer=reference_answer,
                student_answer=student_answer)

    response = code_evaluation(prompt=prompt)

    return (float(response['score']), response['feedback'])

    


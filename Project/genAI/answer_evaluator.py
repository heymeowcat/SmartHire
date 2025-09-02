from genAI.prompts import GET_PROMPT_CODE_EVALUATOR, GET_PROMPT_CONCEPTUAL_FEEDBACK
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

    prompt = GET_PROMPT_CONCEPTUAL_FEEDBACK(
                question_text=question_text,
                reference_answer=reference_answer,
                student_answer=student_answer)

    response = concept_evaluation(prompt=prompt)
    feedback = response.get('feedback', 'No feedback available')

    return (score, feedback)

def similarity_search_score(reference_answer:str, student_answer:str)->float:

    model = SentenceTransformer('all-MiniLM-L6-V2')

    student_embed = model.encode(student_answer, convert_to_tensor=True, normalize_embeddings =True)
    reference_embed = model.encode(reference_answer, convert_to_tensor=True, normalize_embeddings =True)
 
    similarity =  float(util.cos_sim(student_embed, reference_embed).item())

    # Normalize similarity score to avoid in accuracy in short and dummy answer
    low_cut = 0.35
    high_cut = 0.85
    brevity_gamma = 0.6

    if similarity <= low_cut:
        base = 0.0
    elif similarity >=high_cut:
        base = 10.0
    else:
        base = (similarity - low_cut) / (high_cut - low_cut) * 10.0

    #Brevity Penalty to get down score for short answers
    ref_len = max(1, len(reference_answer.split()))
    ans_len = len(student_answer.split())
    ratio = min(1.0, ans_len/ref_len)
    penalty = ratio ** brevity_gamma 
    final = round(base*penalty,2)

    return final


def evaluate_coding_answer(
    question_text:str,
    reference_answer:str,
    student_answer:str
    )->tuple :

    prompt = GET_PROMPT_CODE_EVALUATOR(
                question_text=question_text,
                reference_answer=reference_answer,
                student_answer=student_answer)

    response = code_evaluation(prompt=prompt)

    return (float(response['score']), response['feedback'])




    


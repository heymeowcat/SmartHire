from genAI.prompts import GET_PROMPT_CODE_EVALUATOR
from genAI.generator import code_evaluation

def evaluate_interview_answer(
    question_id:str,
    question_type: str,
    question_text:str,
    reference_answer:str,
    student_answer:str
):
    evaluation_result = None
    if question_type == 'code':
        evaluation_result = evaluate_coding_answer(
            question_text=question_text,
            reference_answer=reference_answer,
            student_answer=student_answer)

    return evaluation_result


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

    return response

    


from genAI.prompts import GET_PROMPT_CODE_EVALUATOR
from genAI.generator import code_evaluation
from transformers import SentenceTranformer, util

# import SentenceTranformer, util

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

def evaluate_conceptual_answer(reference_answer:str, student_answer:str)->tuple:
    pass

def similarity_search_score(reference_answer:str, student_answer:str)->float:

    # model = SentenceTranformer('all-MiniLM-L6-V2')
    
    # input = [reference_answer,student_answer]

    # print('input: ',input)

    # embeds = model.encode(input=True)

    # print('embeds: ',embeds)

    #similarity =  util.cos_sim(embeds[0],embeds[1])

    return 0.0
    return similarity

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

    


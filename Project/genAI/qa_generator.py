from genAI.prompts import GET_PROMPT_QA
from genAI.generator import interview_questions

def generate_interview_questions(
    resume_features: dict,
    job_description: str,
    job_fit_reason:str,
    experience_level:str,
    resume_score: float,
    student_name: str,
    job_title:str
):
    prompt = GET_PROMPT_QA(
        resume_features=resume_features,
        job_description=job_description,
        job_fit_reason=job_fit_reason,
        experience_level=experience_level,
        resume_score=resume_score,
        student_name=student_name,
        job_title=job_title
    )
    response = interview_questions(prompt=prompt)
    return response

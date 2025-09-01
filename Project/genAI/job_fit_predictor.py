from genAI.prompts import GET_PROMPT_JOB_FIT
from genAI.generator import job_fit_evaluation

def job_fit_genai_predict(features, job_description, job_title=""):
    prompt = GET_PROMPT_JOB_FIT(
        features=features,
        job_description=job_description,
        job_title=job_title
    )
    response = job_fit_evaluation(prompt=prompt)
    return response
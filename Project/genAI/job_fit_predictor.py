from genAI.prompts import get_prompt_job_fit
from genAI.generator import job_fit_evaluation

def job_fit_genai_predict(features, job_description, job_title=""):
    prompt = get_prompt_job_fit(
        features=features,
        job_description=job_description,
        job_title=job_title
    )
    response = job_fit_evaluation(prompt=prompt)
    return response
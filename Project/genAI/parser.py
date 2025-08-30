from genAI.prompts import GET_PROMPT_RESUME_FEATURES
from genAI.generator import resume_features

def extract_resume_features(text:str) -> dict:
    prompt = GET_PROMPT_RESUME_FEATURES(resume_text=text)
    response = resume_features(prompt=prompt)
    return response

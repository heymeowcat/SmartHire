from genAI.prompts import get_prompt_resume_features
from genAI.generator import resume_features

def extract_resume_features(text:str) -> dict:
    prompt = get_prompt_resume_features(resume_text=text)
    response = resume_features(prompt=prompt)
    return response

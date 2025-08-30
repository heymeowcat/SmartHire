import google.generativeai as genai
import json
import re

from config import get_gemini_model, GOOGLE_GEMINI_API, GOOGLE_GEMINI_MODEL

genai.configure(api_key=GOOGLE_GEMINI_API)

# uncomment if you prefer to use single key
# model = genai.GenerativeModel(GOOGLE_GEMINI_MODEL)
model = get_gemini_model()


def generate(prompt):
    return model.generate_content(prompt)

def resume_features(prompt:str)-> dict:


    try:
        response = generate(prompt)


        json_text = response.text.strip()
        json_text = re.sub(r'```json\n?', '', json_text)
        json_text = re.sub(r'```\n?', '', json_text)

        result = json.loads(json_text)

        default_result = {
            "full_name": "None",
            "email": "None",
            "phone": "None",
            "education": {
                "degree": "None",
                "major": "None",
                "university": "None",
                "start_date": "None",
                "end_date": "None",
                "grade": "None",
            },
            "total_experience_years": 0.0,
            "education_level": "None",
            "leadership_experience": "None",
            "has_research_work": 0,
            "skills": [],
            "projects": [],
            "certifications": []
        }

        for key, value in result.items():
            if key in default_result:
                default_result[key] = value
            
        return default_result
    
    except Exception as e:
        print(f"Error in resume parsing {str(e)}")
        return {
            "full_name": "None",
            "email": "None",
            "phone": "None",
            "education": {
                "degree": "None",
                "major": "None",
                "university": "None",
                "start_date": "None",
                "end_date": "None",
                "grade": "None",
            },
            "total_experience_years": 0.0,
            "education_level": "None",
            "leadership_experience": "None",
            "has_research_work": 0,
            "skills": [],
            "projects": [],
            "certifications": []
        }

def interview_questions(prompt):
    response = generate(prompt)

    response_text = response.candidates[0].content.parts[0].text

    if response_text.startswith("```json"):
        response_text = response_text.strip("```").replace("json", "", 1).strip()

    try:
        data = json.loads(response_text)
    except json.JSONDecodeError as e:
        print("Error parsing JSON:", e)
        data = None

    return data

def code_evaluation(prompt):
    
    response = generate(prompt)

    response_text = response.candidates[0].content.parts[0].text

    if response_text.startswith("```json"):
        response_text = response_text.strip("```").replace("json", "", 1).strip()

    try:
        data = json.loads(response_text)
    except json.JSONDecodeError as e:
        print("Error parsing JSON:", e)
        data = None

    return data
    

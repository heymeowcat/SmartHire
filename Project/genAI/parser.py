import os
from dotenv import load_dotenv
import google.generativeai as genai
import json
import re
from typing import Dict

load_dotenv()

api_keys = [
    os.getenv('GEMINI_API_KEY_1'),
    os.getenv('GEMINI_API_KEY_2'),
    os.getenv('GEMINI_API_KEY_3'),
    os.getenv('GEMINI_API_KEY_4'),
]

current_key_index = 0

def get_gemini_model():
    global current_key_index
    try:
        genai.configure(api_key=api_keys[current_key_index])
        return genai.GenerativeModel('gemini-1.5-flash')
    except:
        current_key_index = (current_key_index + 1) % len(api_keys)
        genai.configure(api_key=api_keys[current_key_index])
        return genai.GenerativeModel('gemini-1.5-flash')


def extract_resume_features(text: str) -> dict:
    prompt = f"""
    Extract the following information from this resume text and return as JSON:

    Resume Text:
    {text}

    Extract and return JSON with exact structure:
    {{
        "full_name": "extract full name",
        "email": "extract email",
        "phone": "extract phone number",
        "education": {{
            "degree": "extract degree",
            "major": "extract major/field",
            "university": "extract university name",
            "start_date": "extract start date",
            "end_date": "extract end date",
            "grade": "extract grade/GPA"
        }},
        "total_experience_years": calculate total years of experience as float,
        "education_level": "Bachelor's/Master's/PhD/Diploma/None",
        "Leadership_experience": count leadership roles as integer,
        "has_research_work": 1 if research mentioned else 0,
        "skills": ["List", "of", "technical", "skills"],
        "projects": ["List", "of", "prject", "names"],
        "certifications": ["List", "of", "certifications"]
    }}

    Rules:
    - Return valid JSON only
    - Use "None" for missing values
    - Calculate experience from work history
    - Include only technical skills
    - Count leadership positions as integer


    """

    try:
        model = get_gemini_model()
        response = model.generate_content(prompt)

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

